"""Small aggregation and regression checks. They never load model weights."""
import unittest
from pathlib import Path
import json
from run_followup import report, validate, LIVE, VIEWS


class Checks(unittest.TestCase):
    def test_pilot_regression(self):
        audit=json.loads(Path(__file__).with_name("audit.json").read_text(encoding="utf8"))
        a=audit["Qwen3-8B"]
        self.assertEqual(a["depth_0"]["mid_same_M_split"]["both_correct"],137)
        self.assertEqual(a["depth_0"]["success"]["M_supports_both_A_opposes_both"],230)
        self.assertEqual(a["intervention"]["results"]["by_M"]["both"],285)
        self.assertEqual(a["intervention"]["results"]["by_output"]["both"],283)
        self.assertEqual(a["separate"]["back"]["joint_both_orders"],0)
        self.assertEqual(audit["Qwen3-4B"]["intervention"]["results"]["a_up_m_down"]["both"],201)
        self.assertEqual(audit["Qwen3-1.7B"]["intervention"]["results"]["a_up_m_down"]["both"],50)

    def test_count_harm_even_if_pair_failed(self):
        data=[]
        for i in range(3):
            batch=[]
            for v in VIEWS:
                for schema in ("code","flag"):
                    for o in (1,-1):
                        ok=(schema=="code")
                        good={"choice":"correct"}
                        bad={"choice":"foil"}
                        invalid={"choice":"invalid"}
                        r=dict(family=i,view=v,schema=schema,order=o,eligible=ok,arms={"base":[good,bad]})
                        if ok:
                            r["scores"]={"s_M":o==1}
                            r["route"]={"M_gate":"order_both" if o==1 else "request",
                                        "output_gate":"request","output_skip":"base"}
                            for a in LIVE:
                                r["arms"][a]=r["arms"]["base"]
                            r["arms"]["order_both"]=[good,good]
                            r["arms"]["request"]=[invalid,bad]
                        batch.append(r)
            validate(batch,i)
            data.extend(batch)
        tab=report(data)["back0"]
        self.assertEqual((tab["pairs"],tab["matched"]),(12,6))
        m=tab["arms"]["M_gate"]
        self.assertEqual((m["both"],m["both_orders"],m["harmed"],m["calls_harmed"],m["invalid"]),(3,0,0,3,3))
        self.assertEqual(tab["arms"]["order_both"]["both_orders"],3)
        self.assertEqual(tab["paired_contrasts"]["M_gate minus output_gate"]["ci95_pp"],[25.0,25.0])

if __name__=="__main__":
    unittest.main()

