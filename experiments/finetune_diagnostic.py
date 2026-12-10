import torch
from nforge.models.loading import load_model
from nforge.data.induction import make_induction_batch

PATH = "checkpoints/pythia70m_code_lr0.0001.pt"
SEQ_LEN = 50
KEY = [(2, 1), (2, 7), (3, 0), (3, 1), (3, 3), (3, 5), (3, 6)]


def attention_scores(model):
    """Mean attention to the previous token, and to the token after an earlier match (induction)."""
    b = make_induction_batch(model, seq_len=SEQ_LEN, seed=1)
    n_l, n_h = model.cfg.n_layers, model.cfg.n_heads
    with torch.no_grad():
        _, cache = model.run_with_cache(b["clean"], names_filter=lambda n: n.endswith("attn.hook_pattern"))
    prev, ind = torch.zeros(n_l, n_h), torch.zeros(n_l, n_h)
    for l in range(n_l):
        pat = cache[f"blocks.{l}.attn.hook_pattern"]
        prev[l] = torch.diagonal(pat, offset=-1, dim1=-2, dim2=-1)[..., 1:].mean(dim=(0, 2)).cpu()
        ind[l] = torch.diagonal(pat, offset=-(SEQ_LEN - 1), dim1=-2, dim2=-1)[..., 2:].mean(dim=(0, 2)).cpu()
    return prev, ind


def repeat_accuracy(model):
    b = make_induction_batch(model, seq_len=SEQ_LEN, seed=1)
    with torch.no_grad():
        pred = model(b["clean"])[:, :-1].argmax(-1)
    return (pred == b["clean"][:, 1:])[:, SEQ_LEN + 1:2 * SEQ_LEN].float().mean().item()


base = load_model("pythia-70m", step=143000)
tuned = load_model("pythia-70m", step=143000)
tuned.load_state_dict(torch.load(PATH))
tuned.eval()

print(f"Sanity check, repeat accuracy: base {repeat_accuracy(base):.0%} | fine-tuned {repeat_accuracy(tuned):.0%}")
pb, ib = attention_scores(base)
pt, it = attention_scores(tuned)

print(f"\n{'head':>7} {'prev-token attn':>20} {'induction attn':>20}")
print(f"{'':>7} {'base -> tuned':>20} {'base -> tuned':>20}")
for l, h in KEY:
    print(f"{str((l, h)):>7} {pb[l, h]:>9.2f} -> {pt[l, h]:<7.2f} {ib[l, h]:>9.2f} -> {it[l, h]:<7.2f}")


def top3(s):
    n_h = s.shape[1]
    return [((i.item() // n_h, i.item() % n_h), round(s.flatten()[i].item(), 2)) for i in s.flatten().argsort(descending=True)[:3]]


print("\nTop-3 heads by induction attention:")
print("  base:      ", top3(ib))
print("  fine-tuned:", top3(it))
print("Top-3 heads by previous-token attention:")
print("  base:      ", top3(pb))
print("  fine-tuned:", top3(pt))
print("\nDone.")