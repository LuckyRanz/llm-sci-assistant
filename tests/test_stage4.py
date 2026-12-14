"""Regression checks for reference leakage, reward hacking and checkpoint reuse."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from eval_multitask_7b import open_journal
from multitask_protocol import eval_cases
from multitask_scoring import graph_score, next_call_score, raft_score, tool_text


class TestStage4(unittest.TestCase):
    def test_empty_and_invalid_graphs(self):
        gold=[{"head":"A","relation":"USED-FOR","tail":"B"}]
        for s in ("", "{}", '{"triples":[]}'):
            self.assertEqual(graph_score(s,"A and B",gold)["reward"],0)
        self.assertEqual(graph_score("not JSON","A",[])["exact"],0)
        self.assertEqual(graph_score('{"triples":[]}',"A",[])["exact"],1)
        self.assertEqual(graph_score(json.dumps({"triples":gold}),"A and B",gold)["reward"],1)

    def test_hallucinations_and_duplicates_count_as_errors(self):
        t={"head":"A","relation":"USED-FOR","tail":"B"}
        result=graph_score(json.dumps({"triples":[t,t,dict(t,tail="C")]}),"A and B",[t])
        self.assertEqual((result["tp"],result["fp"],result["fn"]),(1,2,0))
        self.assertLess(result["span_grounding"],1)

    def test_native_tool_arguments_and_extra_calls(self):
        gold={"name":"search","arguments":{"top_k":1}}
        schemas=[{"name":"search"}]
        self.assertEqual(next_call_score(tool_text(gold),gold,schemas)["reward"],1)
        self.assertEqual(next_call_score(json.dumps(gold),gold,schemas)["native_format"],0)
        self.assertEqual(next_call_score(tool_text({"name":"search","arguments":{"top_k":True}}),gold,schemas)["arguments_exact"],0)
        self.assertLess(next_call_score(tool_text(gold)*2,gold,schemas)["name_f1"],1)

    def test_citations_are_bound_to_the_right_claim(self):
        prompt="质疑\n[1] doc-A | first\n[2] doc-B | second"
        gold="文档 doc-A 的片段 [1] 不支持这个归属。给出这条关系的是 doc-B 的片段 [2]。"
        wrong="文档 doc-A 的片段 [2] 不支持这个归属。给出这条关系的是 doc-B 的片段 [1]。"
        self.assertEqual(raft_score("raft_misattribution",gold,gold,prompt)["attribution_rule"],1)
        self.assertEqual(raft_score("raft_misattribution",wrong,gold,prompt)["attribution_rule"],0)
        self.assertEqual(raft_score("raft_abstain","无法确定 [2]","",prompt)["abstention_rule"],0)

    def test_later_observation_never_appears_in_next_tool_prompt(self):
        first={"name":"a","arguments":{}}
        second={"name":"b","arguments":{}}
        msgs=[{"role":"system","content":"sys"},{"role":"user","content":"query"},
              {"role":"function_call","content":json.dumps(first)},{"role":"observation","content":"first evidence"},
              {"role":"function_call","content":json.dumps(second)},{"role":"observation","content":"future evidence"},
              {"role":"assistant","content":"answer"}]
        row={"task_type":"agent_test","source_ids":["doc"],"tools":"[]","messages":msgs}
        with patch("multitask_protocol.load_json",return_value=[row,row]):
            cases=eval_cases(Path("."),include_marked=False)
        self.assertEqual(len(cases),2)
        self.assertEqual({len(c["messages"]) for c in cases},{2,4})
        self.assertTrue(all("future evidence" not in str(c["messages"]) for c in cases))

    def test_resume_rejects_changed_weights(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)
            open_journal(p,{"weights":"a"}).close()
            open_journal(p,{"weights":"a"}).close()
            with self.assertRaises(ValueError):
                open_journal(p,{"weights":"b"})


if __name__=="__main__":
    unittest.main()
