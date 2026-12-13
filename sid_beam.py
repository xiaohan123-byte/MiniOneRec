"""Fixed-width hierarchical beam rollouts for three-token Qwen SIDs."""
import torch


def reserve_branches(scores, slots):
    """Second token. Each row of the beam has a distinct first token."""
    batch, width, children = scores.shape
    top = scores.flatten(1).topk(width - slots).indices
    best, child = scores.max(-1)
    best.scatter_(1, top // children, -torch.inf)
    # Every first token has at least one valid child, so there are always
    # at least 'slots' unrepresented branches after width - slots picks.
    parent = best.topk(slots).indices
    reserved = parent * children + child.gather(1, parent)
    return torch.cat((top, reserved), dim=1)


def finish_reserved(scores, slots):
    """Third token. Retain the best child of each reserved path."""
    width, children = scores.shape[1:]
    split = width - slots
    top = scores[:, :split].flatten(1).topk(split).indices
    reserved = scores[:, split:].argmax(-1)
    reserved += torch.arange(split, width, device=scores.device) * children
    return torch.cat((top, reserved), dim=1)


def penalized_indices(scores, first, alpha, beta):
    """Greedy sibling penalties. At depth three each parent is a unique (a,b)."""
    batch, width, children = scores.shape
    adjusted = scores.clone()
    chosen = []
    for _ in range(width):
        index = adjusted.flatten(1).argmax(1, keepdim=True)
        chosen.append(index)
        parent = index // children
        adjusted.flatten(1).scatter_(1, index, -torch.inf)
        adjusted -= alpha * (first == first.gather(1, parent)).unsqueeze(-1)
        if beta:
            adjusted.scatter_add_(1, parent.unsqueeze(-1).expand(-1, -1, children),
                                  scores.new_full((batch, 1, children), -beta))
    return torch.cat(chosen, dim=1)


class SIDBeam:
    def __init__(self, tokenizer, catalog, args, device):
        self.args = args
        encoded = tokenizer([sid + '\n' for sid in sorted(catalog)],
                            add_special_tokens=False)['input_ids']
        if (not encoded or any(len(row) != 4 for row in encoded)
                or len({row[-1] for row in encoded}) != 1
                or len({tuple(row[:3]) for row in encoded}) != len(encoded)):
            raise ValueError('Expected one unique token triple per SID plus a common newline.')
        if args.max_completion_length < 5:
            raise ValueError('Need space for three SID tokens, newline and EOS.')
        paths = [tuple(row[:3]) for row in encoded]
        self.suffix = (encoded[0][-1], tokenizer.eos_token_id)
        self.width = args.num_generations
        # Packed trie. Zero is padding in the node table, never a valid child.
        self.layers = []
        parents = {(): 1}
        for depth in range(1, 4):
            children = sorted({path[:depth] for path in paths})
            if depth == 1 and len(children) < self.width:
                raise ValueError('Beam width exceeds number of distinct first tokens.')
            nodes = {path: i for i, path in enumerate(children, 1)}
            rows = [[] for _ in range(len(parents) + 1)]
            for path in children:
                rows[parents[path[:-1]]].append((path[-1], nodes[path]))
            size = max(map(len, rows))
            table = torch.tensor([row + [(0, 0)] * (size - len(row)) for row in rows],
                                 device=device, dtype=torch.long)
            self.layers.append(table)
            parents = nodes

    @torch.no_grad()
    def generate(self, model, prompts, mask):
        """Prefill once per prompt, then reorder KV rows at each pruning step."""
        batch, width = len(prompts), self.width
        device = prompts.device
        node = torch.ones((batch, 1), dtype=torch.long, device=device)
        scores = torch.zeros((batch, 1), device=device)
        paths = prompts
        ids = prompts
        cache = None
        for depth in range(5):
            positions = mask.long().cumsum(-1) - 1
            positions.masked_fill_(mask == 0, 1)
            out = model(input_ids=ids, attention_mask=mask, use_cache=True,
                        past_key_values=cache, position_ids=positions[:, -ids.size(1):],
                        logits_to_keep=1, return_dict=True)
            cache = out.past_key_values
            logp = out.logits[:, -1].float().log_softmax(-1)
            del out
            if depth < 3:
                tokens, nodes = self.layers[depth][node].unbind(-1)
                local = logp.gather(1, tokens.flatten(0, 1)).view_as(tokens)
                raw = (scores.unsqueeze(-1) + local).masked_fill_(nodes == 0, -torch.inf)
                if depth == 0:
                    # Match beam sampling with one EOS: sample 2G without
                    # replacement, then keep G by the unmodified model score.
                    first = raw[:, 0]
                    pool = torch.multinomial(first.softmax(-1), min(2 * width, first.size(1)))
                    choice = pool.gather(1, first.gather(1, pool).topk(width).indices)
                elif self.args.sampling == 'exp3':
                    select = reserve_branches if depth == 1 else finish_reserved
                    choice = select(raw, self.args.explore_slots)
                else:
                    choice = penalized_indices(
                        raw, paths[:, prompts.size(1)].view(batch, width),
                        self.args.prefix_penalty, self.args.pair_penalty if depth == 2 else 0.)
                scores = raw.flatten(1).gather(1, choice)
                node = nodes.flatten(1).gather(1, choice)
                ids = tokens.flatten(1).gather(1, choice).reshape(-1, 1)
                offset = torch.arange(batch, device=device)[:, None] * raw.size(1)
                parent = (offset + choice // raw.size(2)).flatten()
                paths = paths.index_select(0, parent)
                mask = mask.index_select(0, parent)
                cache.reorder_cache(parent)
            else:
                token = self.suffix[depth - 3]
                scores += logp[:, token].reshape(batch, width)
                ids = paths.new_full((batch * width, 1), token)
            paths = torch.cat((paths, ids), dim=1)
            mask = torch.cat((mask, torch.ones_like(ids)), dim=1)

        if not scores.isfinite().all():
            raise RuntimeError('Invalid path or nonfinite beam score.')
        # Penalties affect selection only. Include newline and EOS in rank reward.
        scores, order = scores.sort(dim=1, descending=True, stable=True)
        rows = order + torch.arange(batch, device=device)[:, None] * width
        return paths.index_select(0, rows.flatten()), scores
