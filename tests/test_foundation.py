import unittest

import numpy as np
import pandas as pd

from dwts_voting.audit import audit_data
from dwts_voting.contexts import prepare_contexts
from dwts_voting.events import event_score_totals, settlement_events
from dwts_voting.rules import rule_for_season

from support import processed, raw, raw_snapshot


class FoundationRegressionTests(unittest.TestCase):
    def test_raw_data_is_not_modified(self):
        processed()
        pd.testing.assert_frame_equal(raw(), raw_snapshot())

    def test_table_contract(self):
        data = processed()
        self.assertEqual(len(data.contestants), 421)
        self.assertEqual(len(data.panel), 2777)
        self.assertEqual(len(settlement_events(data.events)), 335)
        self.assertEqual(data.contestants.season.nunique(), 34)
        self.assertFalse(data.contestants.contestant_id.duplicated().any())
        self.assertFalse(data.panel.duplicated(["contestant_id", "week"]).any())
        self.assertTrue((data.panel.judge_total > 0).all())
        shares = data.panel.groupby(["season", "week"]).judge_share.sum()
        self.assertTrue(((shares - 1).abs() < 1e-10).all())

    def test_season_rule_mapping(self):
        self.assertEqual(rule_for_season(1), "rank")
        self.assertEqual(rule_for_season(2), "rank")
        self.assertEqual(rule_for_season(3), "percentage")
        self.assertEqual(rule_for_season(27), "percentage")
        self.assertEqual(rule_for_season(28), "rank")
        self.assertEqual(rule_for_season(34), "rank")

    def test_event_kinds_and_validation_denominator(self):
        events = processed().events
        kinds = events.kind.value_counts()
        self.assertEqual(int(kinds["elimination"]), 257)
        self.assertEqual(int(kinds["none"]), 44)
        self.assertEqual(int(kinds["finale"]), 27)
        self.assertEqual(int(kinds["finale_staged"]), 7)
        self.assertEqual(int(kinds["administrative"]), 11)
        self.assertEqual(int(events.in_validation.sum()), 238)

    def test_staged_and_descriptive_finales(self):
        events = processed().events.set_index("event_id")
        staged = processed().events[processed().events.kind.eq("finale_staged")]
        self.assertEqual(sorted(staged.season), [16, 17, 18, 19, 21, 23, 25])
        self.assertFalse(staged.in_validation.any())
        row = events.loc["S17-W11"]
        self.assertFalse(row.verified)
        self.assertTrue(row.likelihood_one)
        self.assertFalse(row.in_validation)

    def test_special_settlement_events(self):
        data = processed()
        events = data.events.set_index("event_id")
        regular = events.loc["S18-W02"]
        self.assertEqual(regular.kind, "elimination")
        self.assertEqual(int(regular.k_eliminated), 1)
        self.assertEqual(regular.eliminated_names, "Sean Avery")
        self.assertEqual(int(regular.n_candidates), 11)
        self.assertFalse(regular.in_validation)
        self.assertEqual(regular.vote_weeks, "1")
        self.assertEqual(regular.evidence_status, "stages_unresolved")
        pre = events.loc["S18-W02-PRE"]
        self.assertEqual(pre.kind, "administrative")
        self.assertEqual(pre.eliminated_names, "Diana Nyad")
        self.assertFalse(pre.in_validation)
        cumulative = events.loc["S33-W02"]
        self.assertEqual(cumulative.score_weeks, "1+2")
        self.assertEqual(cumulative.vote_weeks, "1+2")
        self.assertEqual(int(cumulative.k_eliminated), 2)
        self.assertEqual(cumulative.evidence_status, "episode_verified")
        self.assertEqual(
            events.loc["S33-W04"].evidence_status, "tentative_rule"
        )
        self.assertEqual(events.loc["S34-W02"].tie_policy, "fan_first")
        totals = event_score_totals(data.panel, cumulative)
        tori = totals.loc[totals.contestant_id.eq("S33-C001"), "judge_total"]
        self.assertEqual(float(tori.iloc[0]), 36.0)

    def test_verified_carryover_distinguishes_score_and_vote_windows(self):
        data = processed()
        contexts = {
            c.event_id: c
            for c in prepare_contexts(data.panel, data.events)
        }
        for season in (28, 29):
            context = contexts[f"S{season}-W02"]
            self.assertEqual(
                (context.score_weeks, context.vote_weeks), ("1+2", "2")
            )
            self.assertTrue(context.in_validation)
            self.assertEqual(context.vote_scope, "weekly")
        for season, week in ((28, 4), (28, 6), (30, 2), (34, 2), (34, 6)):
            context = contexts[f"S{season:02d}-W{week:02d}"]
            self.assertEqual(context.score_weeks, f"{week - 1}+{week}")
            self.assertEqual(context.score_weeks, context.vote_weeks)
            self.assertEqual(context.vote_scope, "pooled")
            self.assertTrue(context.in_validation)
            rows = data.panel[
                (data.panel.season == season)
                & data.panel.week.isin([week - 1, week])
            ]
            totals = rows.groupby("contestant_id").judge_total.sum()
            np.testing.assert_allclose(
                context.judge_total,
                totals.loc[context.contestant_ids],
            )

    def test_withdrawals_are_administrative(self):
        admin = processed().events[processed().events.kind.eq("administrative")]
        self.assertEqual(int((admin["mode"] == "withdrawal").sum()), 10)
        self.assertEqual(
            int((admin["mode"] == "pre_announced_elimination").sum()), 1
        )
        self.assertFalse(admin.in_validation.any())

    def test_audit_known_anomaly(self):
        summary, anomalies = audit_data(raw(), processed())
        self.assertEqual(summary["scores"]["cells_nonmissing"], 13783)
        self.assertEqual(summary["scores"]["cells_zero"], 4671)
        self.assertEqual(summary["scores"]["cells_above_10"], 221)
        self.assertEqual(summary["processed"]["withdrawals"], 10)
        missing = anomalies[anomalies.type.eq("elimination_week_without_scores")]
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing.iloc[0].celebrity_name, "Diana Nyad")
        self.assertEqual(int(missing.iloc[0].week), 2)


if __name__ == "__main__":
    unittest.main()
