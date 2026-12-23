"""Unit tests for histoflow_role (including closed-form 2D Gaussian CNF sign verification)."""

import math
import unittest
import torch

from histoflow_role import FIELD_TO_ID, ROLE_COMPETE, ROLE_USE
from histoflow_role.eval_role import (
    compute_auroc,
    evaluate_role_localization,
    fit_role_flow_and_calibrator,
)
from histoflow_role.flow_model import (
    RoleCalibrator,
    RoleFlowModel,
    cnf_log_prob_reverse_ode,
)


def _make_fake_event(event_idx: int, role_is_use: bool, rng: torch.Generator, rel_start: float = 0.2):
    shift = 2.0 if role_is_use else -2.0
    sc_n = torch.randn(30, generator=rng) * 0.2
    sc_d = torch.randn(30, generator=rng) * 0.2 + shift
    d0n = torch.randn(16, generator=rng)
    d0n = d0n / d0n.norm().clamp_min(1e-8)
    d0d = torch.randn(16, generator=rng) * 0.1 + (0.5 if role_is_use else -0.5)
    d1n = torch.randn(16, generator=rng)
    d1n = d1n / d1n.norm().clamp_min(1e-8)
    d1d = torch.randn(16, generator=rng) * 0.1 + (0.6 if role_is_use else -0.6)
    return dict(
        event_idx=event_idx,
        scalar_null=sc_n,
        scalar_delta=sc_d,
        dir_s0_null=d0n,
        dir_s0_delta=d0d,
        dir_s1_null=d1n,
        dir_s1_delta=d1d,
        rel_start=rel_start,
        rel_len=0.1,
    )


class TestHistoFlowRole(unittest.TestCase):
    def test_cnf_exact_2d_gaussian_sign_and_density(self):
        """Verify reverse-ODE CNF sign: z_1 ~ N(mu, diag(sigma^2)) with linear OT velocity."""
        # For linear flow z_t = (1-t)*z_0 + t*(mu + sigma*z_0) = t*mu + ((1-t) + t*sigma)*z_0,
        # exact marginal velocity is v(z, t) = (sigma - 1)/((1-t) + t*sigma) * (z - t*mu) + mu.
        mu = torch.tensor([1.5, -0.8], dtype=torch.float32)
        sigma = torch.tensor([2.0, 0.5], dtype=torch.float32)

        def linear_ot_vel(z: torch.Tensor, t_col: torch.Tensor) -> torch.Tensor:
            a_t = (1.0 - t_col) + t_col * sigma  # [B, 2]
            return ((sigma - 1.0) / a_t) * (z - t_col * mu) + mu

        z1 = torch.tensor([[1.5, -0.8], [3.5, -0.3], [-0.5, -1.3]], dtype=torch.float32)
        log_p_ode, z0_sq, int_div = cnf_log_prob_reverse_ode(
            linear_ot_vel, z1, steps=40, exact_max_dim=16
        )

        # Analytical log N(z1; mu, diag(sigma^2))
        log_p_true = (
            -0.5 * (((z1 - mu) / sigma).square().sum(dim=-1))
            - sigma.log().sum()
            - 0.5 * 2 * math.log(2.0 * math.pi)
        )
        # Analytical int_0^1 div v dt = sum(log(sigma)) = log(2.0) + log(0.5) = 0.0
        for i in range(z1.shape[0]):
            self.assertAlmostEqual(float(log_p_ode[i]), float(log_p_true[i]), places=3)
            self.assertAlmostEqual(float(int_div[i]), float(sigma.log().sum()), places=3)

        # Non-unit determinant check: sigma = [2.0, 2.0] -> int_div = 2*log(2) > 0, log_p decreases by 2*log(2)
        sigma2 = torch.tensor([2.0, 2.0], dtype=torch.float32)

        def vel2(z: torch.Tensor, t_col: torch.Tensor) -> torch.Tensor:
            a_t = (1.0 - t_col) + t_col * sigma2
            return ((sigma2 - 1.0) / a_t) * (z - t_col * mu) + mu

        lp2, _, div2 = cnf_log_prob_reverse_ode(vel2, z1, steps=40, exact_max_dim=16)
        lp2_true = (
            -0.5 * (((z1 - mu) / sigma2).square().sum(dim=-1))
            - sigma2.log().sum()
            - 0.5 * 2 * math.log(2.0 * math.pi)
        )
        for i in range(z1.shape[0]):
            self.assertAlmostEqual(float(lp2[i]), float(lp2_true[i]), places=3)
            self.assertAlmostEqual(float(div2[i]), float(sigma2.log().sum()), places=3)

    def test_compute_auroc(self):
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(compute_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertIsNone(compute_auroc([1, 1], [0.2, 0.8]))

    def test_end_to_end_role_flow_detection_and_persistence(self):
        rng = torch.Generator().manual_seed(42)
        train_records = []
        for fam in range(25):
            # Normal switching trajectories on Wide
            s0 = dict(
                side=0,
                choice="correct",
                flag=True,
                mark=True,
                events=[_make_fake_event(0, True, rng, 0.1), _make_fake_event(1, False, rng, 0.6)],
                global_risk=dict(mlp_attn_mean=0.1, js_t3=0.5, js_t1=0.2),
            )
            s1 = dict(
                side=1,
                choice="correct",
                flag=True,
                mark=True,
                events=[_make_fake_event(0, False, rng, 0.1), _make_fake_event(1, True, rng, 0.6)],
                global_risk=dict(mlp_attn_mean=0.1, js_t3=0.5, js_t1=0.2),
            )
            train_records.append(
                dict(
                    meta=dict(family=fam, v=0, o=1, view="wide"),
                    prefix_aligned=True,
                    both_correct_same_order=True,
                    both_late=False,
                    both_early=False,
                    sides=[s0, s1],
                )
            )

        model, cal, info = fit_role_flow_and_calibrator(
            train_records, dir_dim=4, hidden=32, epochs=40, cnf_steps=6, seed=13
        )
        self.assertIsNotNone(model)
        self.assertIsNotNone(cal)
        self.assertTrue(info["support"]["wide_to_back_ood"])

        self.assertFalse(set(info["support"]["train_ids"]) & set(info["support"]["cal_ids"]))
        self.assertIsNone(fit_role_flow_and_calibrator(train_records[:1]*4)[0])
        with self.assertRaises(ValueError):
            evaluate_role_localization(train_records, model, cal)
        # Build test records on Back: half normal switching, half hijacked (event 1 behaves like `use` on both queries!)
        test_records = []
        for fam in range(8):
            hijacked = fam % 2 == 0
            if hijacked:
                # Query 0 wants event 0, but event 1 behaves like `use` -> rival
                s0 = dict(
                    side=0,
                    choice="rival",
                    flag=True,
                    mark=True,
                    events=[_make_fake_event(0, False, rng, 0.1), _make_fake_event(1, True, rng, 0.8)],
                    global_risk=dict(mlp_attn_mean=0.9, js_t3=0.02, js_t1=0.0),
                )
                s1 = dict(
                    side=1,
                    choice="correct",
                    flag=True,
                    mark=True,
                    events=[_make_fake_event(0, False, rng, 0.1), _make_fake_event(1, True, rng, 0.8)],
                    global_risk=dict(mlp_attn_mean=0.8, js_t3=0.02, js_t1=0.0),
                )
            else:
                s0 = dict(
                    side=0,
                    choice="correct",
                    flag=True,
                    mark=True,
                    events=[_make_fake_event(0, True, rng, 0.1), _make_fake_event(1, False, rng, 0.8)],
                    global_risk=dict(mlp_attn_mean=0.1, js_t3=0.5, js_t1=0.2),
                )
                s1 = dict(
                    side=1,
                    choice="correct",
                    flag=True,
                    mark=True,
                    events=[_make_fake_event(0, False, rng, 0.1), _make_fake_event(1, True, rng, 0.8)],
                    global_risk=dict(mlp_attn_mean=0.1, js_t3=0.5, js_t1=0.2),
                )
            test_records.append(
                dict(
                    meta=dict(family=100 + fam, v=0, o=1, view="back"),
                    prefix_aligned=True,
                    both_correct_same_order=not hijacked,
                    both_late=hijacked,
                    both_early=False,
                    sides=[s0, s1],
                )
            )

        out, table = evaluate_role_localization(test_records, model, cal, cnf_steps=6)
        back_vm = out["views"]["back"]["scorers"]["vel_mid"]
        back_cnf = out["views"]["back"]["scorers"]["cnf_nll"]
        self.assertGreater(back_vm["role_known_harm_auroc"], 0.85)
        self.assertGreater(back_vm["role_free_persist_auroc"], 0.85)
        self.assertGreater(back_cnf["role_known_harm_auroc"], 0.85)
        self.assertEqual(len(table), 8*4*4)
        self.assertEqual(len(set(row["scorer"] for row in table)), 4)
        from histoflow_role.methods import method_records, VARIANTS
        for rec in train_records + test_records:
            for side in rec["sides"]:
                for ev in side["events"]:
                    ev["response"] = torch.randn(36, generator=rng)
        for variants in VARIANTS.values():
            for variant in variants:
                with self.subTest(method=variant):
                    train = list(method_records(train_records, variant))
                    test = list(method_records(test_records, variant))
                    net, cal2, _ = fit_role_flow_and_calibrator(
                        train, epochs=1, hidden=16, cnf_steps=2, use_pos_control=True)
                    _, scored = evaluate_role_localization(test, net, cal2, cnf_steps=2)
                    self.assertEqual(len(scored), 128)
                    ev = test[0]["sides"][0]["events"][0]
                    if variant.startswith("T") or variant == "CF_switch":
                        changed = dict(ev, context=tuple(t + 1 for t in ev["context"]))
                        self.assertTrue(torch.equal(net.proj.transform(ev), net.proj.transform(changed)))
                        self.assertFalse(torch.equal(net._cond_for(ev,0,0), net._cond_for(changed,0,0)))
        test_records[0]["prefix_aligned"] = False
        self.assertEqual(next(method_records(test_records, "CF_switch"))["sides"], [None, None])
        test_records[1]["sides"][0] = None
        out, table = evaluate_role_localization(test_records, model, cal, cnf_steps=2)
        view = out["views"]["back"]
        self.assertEqual(view["persistent_pairs"], 6)
        self.assertEqual(view["binary_calls"], 15)
        self.assertEqual(view["missing_boundary"], 1)
        self.assertTrue(all(r["persistent"] is None for r in table if r["family"] in (100,101)))

    def test_high_dim_batch_and_position_control(self):
        rng = torch.Generator().manual_seed(17)
        rows = []
        for i in range(12):
            e = _make_fake_event(i%2, i%2==0, rng)
            e["scalar_null"] = torch.randn(72, generator=rng)
            rows.append(dict(event_rec=e, role=i%2, field_id=0))
        model, _ = RoleFlowModel.fit(rows, epochs=1, hidden=16)
        a = rows[0]["event_rec"]
        b = dict(a, rel_start=.9)
        one = model.score_event_all(a, 0, cnf_steps=2)
        batch = model.score_many([a,b], 0, cnf_steps=2)
        for score in one:
            for role in ("use", "compete"):
                self.assertAlmostEqual(one[score][role], batch[0][score][role], delta=1e-3)
                self.assertAlmostEqual(batch[0][score][role], batch[1][score][role], delta=1e-3)
        with self.assertRaises(ValueError):
            RoleCalibrator({}).percentile("vel_data", "use", 0, .1)


if __name__ == "__main__":
    unittest.main()
