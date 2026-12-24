import unittest
from run_event_rescue import build, VIEWS, METHODS, summarize, verify_rows


class EventTests(unittest.TestCase):
    def test_pairs(self):
        for f in range(4):
            for q in range(4):
                for o in [1,-1]:
                    a=build(4501102,f,"back",o,q)
                    b=build(4501102,f,"back",-o,q)
                    c=build(4501102,f,"agree",o,q)
                    self.assertEqual(a["gold"],b["gold"])
                    self.assertEqual(a["gold"],c["gold"])
                    self.assertEqual(a["meta"]["values"],b["meta"]["values"][::-1])
                    self.assertEqual(len(set(a["meta"]["values"])),4)
                    self.assertEqual(len(set(c["meta"]["values"])),1)
                    change=lambda r:[i for i,(x,y) in enumerate(zip(a["messages"],r["messages"])) if x!=y]
                    self.assertEqual(len(change(c)),3)
                    for j,event in enumerate(a["events"]):
                        if j!=a["meta"]["target"]:
                            self.assertEqual(change(build(4501102,f,"back",o,q,j)),[event])

    def test_denominators(self):
        data=[]
        for v in VIEWS:
            for o in [1,-1]:
                for q in range(4):
                    m=build(1,1,v,o,q)["meta"]
                    m["family"]=0
                    i=(m["target"]+1)%4
                    bad=v=="back" and q==0
                    arms={k:dict(choice="correct" if k==str(i) else "rival")
                          for k in ["0","1","2","3","sham","reverse","full","lock_mlp"]}
                    data.append(dict(meta=m,base=dict(choice="rival" if bad else "correct",selected=i),
                        picks={k:i for k in METHODS+("blind",)},arms=arms,
                        replacement={str(j):dict(tracks=j==i,choice="rival") for j in range(4)
                                     if j!=m["target"]} if bad else {}))
        verify_rows(data,0)
        t=summarize(data)["back"]
        self.assertEqual(t["agree_to_back"]["new_rivals"],2)
        self.assertEqual(t["arms"]["joint"]["rescue"],2)
        self.assertEqual(t["arms"]["sham"]["harm"],6)
        self.assertEqual(t["localization"]["tracks_new_digit"]["hits"]["mlp"],2)
        self.assertAlmostEqual(t["random_expected_rescue"],2/3)
