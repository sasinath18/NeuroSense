"""Synthetic StressID data-contract and participant-held-out tests."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from ml_model.stressid_research.stressid_train import StressIDSchemaError,build_tables,evaluate,grouped_splits,read_labels

def sample_files(root):
    phys=[]; face=[]; labels=[]
    for p in range(20):
        for t,task in enumerate(("Counting1","Math","Speaking","Video1")):
            y=(p+t)%2; key=f"sub{p:02d}_{task}"
            labels.append({"subject/task":key,"binary-stress":y})
            phys.append({"record_id":key,"meanHR":70+y*3+p*.1,"mean_eda":.2+y*.03+p*.001,"RMSSD":25+p*.1-y})
            face.append({"id":key,"mean_AU01_r":.1+y*.05+p*.001,"mean_AU04_r":.3-y*.04+p*.001,"mean_gaze_angle_x":.01*p})
    face=[r for r in face if r["id"]!="sub00_Video1"]
    phys=[r for r in phys if r["record_id"]!="sub01_Counting1"]
    paths=(root/"phys.csv",root/"face.csv",root/"labels.csv")
    pd.DataFrame(phys).to_csv(paths[0],index=False); pd.DataFrame(face).to_csv(paths[1],index=False); pd.DataFrame(labels).to_csv(paths[2],index=False)
    return paths

class SchemaTests(unittest.TestCase):
    def test_joins_and_keeps_missing_modalities_out_of_fusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tables,cols,audit=build_tables(*sample_files(Path(tmp)))
            self.assertEqual(len(tables["physiological"]),79); self.assertEqual(len(tables["face"]),79)
            self.assertEqual(len(tables["paired"]),78); self.assertEqual(audit["paired_participants"],20)
            self.assertEqual(cols["physiological"],["meanHR","mean_eda","RMSSD"])
            self.assertEqual(cols["face"],["mean_AU01_r","mean_AU04_r","mean_gaze_angle_x"])
    def test_rejects_nonbinary_stress_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"labels.csv"; pd.DataFrame({"subject/task":["s1_Counting1","s2_Math"],"binary-stress":[0,2]}).to_csv(path,index=False)
            with self.assertRaises(StressIDSchemaError): read_labels(path)
    def test_rejects_missing_target_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"labels.csv"; pd.DataFrame({"subject/task":["s1_Counting1"]}).to_csv(path,index=False)
            with self.assertRaises(StressIDSchemaError): read_labels(path)
    def test_rejects_duplicate_feature_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p,f,l=sample_files(Path(tmp)); frame=pd.read_csv(f); pd.concat([frame,frame.iloc[[0]]]).to_csv(f,index=False)
            with self.assertRaises(StressIDSchemaError): build_tables(p,f,l)

class GroupValidationTests(unittest.TestCase):
    def test_participants_disjoint_and_oof_coverage_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            tables,cols,_=build_tables(*sample_files(Path(tmp))); frame=tables["paired"]
            for tr,te in grouped_splits(frame):
                self.assertFalse(set(frame.iloc[tr].participant_id)&set(frame.iloc[te].participant_id))
            report,oof=evaluate(frame,cols["physiological"],"synthetic")
            self.assertEqual(report["n_participants"],20); self.assertEqual(len(oof),len(frame))
            self.assertTrue(oof.record_id_sha256.str.len().eq(64).all())

if __name__=="__main__": unittest.main()
