"""Does --lora-alpha give LoRA's B a larger effective learning rate under AdamW?

A tiny LoRA layer y = x (W + s A B), trained on a fixed regression target. Run 1: alpha x lambda (scale lambda*s), one learning
rate eta. Run 2: scale s, two parameter groups, A at eta and B at lambda*eta (LoRA+). With B starting at zero, B' = B / lambda,
so the update s' A B' = s A B, A's gradient is the same and B's is lambda times larger, which AdamW's normalization removes.
Compared in the space that matters: D = scale * A @ B after each step, float64."""
import torch

def run(scale, lr_a, lr_b, wd, eps, steps=200, seed=0, clip=None):
    g = torch.Generator().manual_seed(seed)
    k, m, r, n = 24, 16, 4, 64
    x = torch.randn(n, k, generator=g, dtype=torch.float64)
    w = torch.randn(k, m, generator=g, dtype=torch.float64) / k ** 0.5
    target = x @ (w + 0.3 * torch.randn(k, m, generator=g, dtype=torch.float64) / k ** 0.5)
    a = (torch.randn(k, r, generator=g, dtype=torch.float64) / k ** 0.5).requires_grad_()
    b = torch.zeros(r, m, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.AdamW([{"params": [a], "lr": lr_a}, {"params": [b], "lr": lr_b}], betas=(0.9, 0.999), eps=eps,
                            weight_decay=wd)
    out = []
    for _ in range(steps):
        loss = ((x @ (w + scale * a @ b) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_([a, b], clip)
        opt.step()
        out.append((scale * a @ b).detach().clone())
    return out, loss.item()

def gap(p, q):
    return max(float((u - v).norm() / max(v.norm(), 1e-300)) for u, v in zip(p, q))

s, eta = 2.0, 1e-3
print("lambda  wd     eps     clip   max rel |D_alpha - D_groups| over 200 steps   final losses")
for lam in (1, 4, 16):
    for wd, eps, clip in ((0.0, 1e-8, None), (0.01, 1e-8, None), (0.0, 1e-4, None), (0.0, 1e-8, 0.1)):
        alpha, la = run(lam * s, eta, eta, wd, eps, clip=clip)
        groups, lg = run(s, eta, lam * eta, wd, eps, clip=clip)
        same, l1 = run(s, eta, eta, wd, eps, clip=clip)
        print(f"{lam:>6}  {wd:<5}  {eps:<6g}  {str(clip):<5}  {gap(alpha, groups):.3e}   (vs plain: {gap(same, groups):.3e})   {la:.6f} {lg:.6f}")
