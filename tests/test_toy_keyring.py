"""Appendix A of the build spec: the toy keyring simulation.

Cross-domain transfer cannot separate missing coverage from different geometry,
and pooled-against-local can. The data is synthetic: it checks the logic of the
experiment and says nothing about real models.

Run as a test:    pytest tests/test_toy_keyring.py
Print the table:  python tests/test_toy_keyring.py
"""

import numpy as np

# Two synthetic 'models', A and B, embed the same latent world z.
#   one-key world: B = SCALE * z @ QB + offset            one rotation relates A and B
#   keyring world: B = SCALE * (z @ G_d) @ QB + offset    G_d rotates the shared latent dims
#                                                          differently in each domain d
# Each domain varies along CORE shared dims plus SPEC dims of its own, around its own centroid.

D, CORE, SPEC = 4, 40, 20
dA, dB, PRIV, NOISE, SCALE, CENT_SD = 256, 320, 30, 0.1, 1.7, 1.0
M = CORE + D * SPEC
N_TRAIN, N_TEST, SEEDS = 2000, 500, 5


def orth_rows(m, d, rng):
    q, _ = np.linalg.qr(rng.standard_normal((d, m)))
    return q.T


def make_world(rng, keyring):
    w = dict(QA=orth_rows(M, dA, rng), QB=orth_rows(M, dB, rng),
             PA=orth_rows(PRIV, dA, rng), PB=orth_rows(PRIV, dB, rng),
             cents=rng.standard_normal((D, M)) * CENT_SD,
             offB=rng.standard_normal(dB) * 3.0, G=[])
    for d in range(D):
        g = np.eye(M)
        if keyring:
            q, _ = np.linalg.qr(rng.standard_normal((CORE, CORE)))
            g[:CORE, :CORE] = q
        w['G'].append(g)
    return w


def sample(w, d, n, rng):
    u = np.zeros((n, M))
    u[:, :CORE] = rng.standard_normal((n, CORE))
    u[:, CORE + d * SPEC: CORE + (d + 1) * SPEC] = rng.standard_normal((n, SPEC))
    z = u + w['cents'][d]
    hA = z @ w['QA'] + rng.standard_normal((n, PRIV)) @ w['PA'] + NOISE * rng.standard_normal((n, dA))
    hB = (SCALE * ((z @ w['G'][d]) @ w['QB'] + rng.standard_normal((n, PRIV)) @ w['PB'])
          + w['offB'] + NOISE * rng.standard_normal((n, dB)))
    return hA, hB


def fit_rotation(A, B):
    # centre, rotation from the SVD of the cross-covariance, one global scale
    muA, muB = A.mean(0), B.mean(0)
    At, Bt = A - muA, B - muB
    U, _, Vt = np.linalg.svd(At.T @ Bt, full_matrices=False)
    R = U @ Vt
    s = np.linalg.norm(Bt) / np.linalg.norm(At)
    return lambda X: muB + s * (X - muA) @ R


def r2(Bhat, B):
    return 1 - ((B - Bhat) ** 2).sum() / ((B - B.mean(0)) ** 2).sum()


def top1(Bhat, B):
    # cosine retrieval after removing each set's own mean
    X = Bhat - Bhat.mean(0)
    Y = B - B.mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return float((np.argmax(X @ Y.T, axis=1) == np.arange(len(B))).mean())


def run(keyring, n=N_TRAIN):
    acc = {}
    for seed in range(SEEDS):
        rng = np.random.default_rng(1000 * seed + n + int(keyring))
        w = make_world(rng, keyring)
        tr = [sample(w, d, n, rng) for d in range(D)]
        te = [sample(w, d, N_TEST, rng) for d in range(D)]
        per_dom = [fit_rotation(*tr[d]) for d in range(D)]
        pooled = fit_rotation(np.vstack([t[0] for t in tr]), np.vstack([t[1] for t in tr]))
        k = n // D
        pooled_same_n = fit_rotation(np.vstack([t[0][:k] for t in tr]), np.vstack([t[1][:k] for t in tr]))
        for j in range(D):
            A, B = te[j]
            others = fit_rotation(np.vstack([tr[d][0] for d in range(D) if d != j]),
                                  np.vstack([tr[d][1] for d in range(D) if d != j]))
            preds = {'same_domain': per_dom[j](A), 'all_domains': pooled(A),
                     'all_domains_same_n': pooled_same_n(A), 'all_other_domains': others(A)}
            for name, Bhat in preds.items():
                acc.setdefault(name, []).append((r2(Bhat, B), top1(Bhat, B)))
            for i in range(D):
                if i != j:
                    Bhat = per_dom[i](A)
                    acc.setdefault('one_other_domain', []).append((r2(Bhat, B), top1(Bhat, B)))
    return {name: tuple(np.array(v).mean(0).round(3)) for name, v in acc.items()}


def test_toy_keyring():
    one_key, keyring = run(False), run(True)
    # 1. R2 collapses across domains in BOTH worlds, so a collapse identifies neither.
    assert one_key['one_other_domain'][0] < -1 and keyring['one_other_domain'][0] < -1
    # 2. One key: the pooled rotation matches the in-domain rotation.
    assert one_key['all_domains'][0] >= one_key['same_domain'][0] - 0.05
    # 3. Keyring: the pooled rotation falls well short of the in-domain rotation.
    assert keyring['all_domains'][0] <= keyring['same_domain'][0] - 0.3
    # 4. Retrieval across domains survives only where one key exists.
    assert keyring['one_other_domain'][1] < 0.05 < one_key['one_other_domain'][1]


# Everything above is Appendix A as written. The printer below is an addition:
# it rebuilds the appendix table so the port can be compared with the spec by eye.
ROWS = [('same_domain', 'The same domain'),
        ('one_other_domain', 'One other domain'),
        ('all_other_domains', 'All other domains'),
        ('all_domains_same_n', 'All domains, same total size'),
        ('all_domains', 'All domains')]


def print_table():
    one_key, keyring = run(False), run(True)
    print(f"{'Rotation fit on':<30}{'One-key R2':>12}{'One-key top-1':>15}{'Keyring R2':>12}{'Keyring top-1':>15}")
    for key, label in ROWS:
        print(f"{label:<30}{one_key[key][0]:>12.3f}{one_key[key][1]:>15.3f}"
              f"{keyring[key][0]:>12.3f}{keyring[key][1]:>15.3f}")


if __name__ == '__main__':
    print_table()
