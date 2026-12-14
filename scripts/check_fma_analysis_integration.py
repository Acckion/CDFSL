"""Synthetic file-level analysis check. All fixtures live in temporary storage."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np

from analyze_fma_task_sample import main


def main_check():
    with tempfile.TemporaryDirectory(prefix="fma_analysis_software_fixture_") as folder:
        run = Path(folder)
        tasks = []
        completed = []
        roles = np.array(["A"]*25+["B"]*25+["Q"]*75)
        labels = np.concatenate([np.repeat(np.arange(5),5)]*2+[np.repeat(np.arange(5),15)])
        domains = [("CropDiseases","CropDiseases"),("EuroSAT RGB","EuroSAT"),("ISIC 2018 Task 3","ISIC"),("ChestX","ChestX")]
        for dataset,disk in domains:
            tasks.append({"dataset":dataset,"disk":disk,"labels":labels.tolist(),"roles":roles.tolist()})
            for support in ["A","B"]:
                for seed in [0,1]:
                    for condition in ["independent_CE","FMA"]:
                        name=f"{disk}_{support}_s{seed}_{condition}"
                        completed.append(name)
                        out=run/name
                        out.mkdir()
                        settings={"condition":condition,"support_role":support,"seed":seed,"initial_state_sha256":f"synthetic_seed{seed}"}
                        (out/"fit_settings.json").write_text(json.dumps(settings))
                        scores=np.eye(5,dtype=np.float32)[labels]
                        if condition=="FMA":
                            # Two originally correct queries become the same wrong class as expert.
                            scores[50]=np.eye(5,dtype=np.float32)[1]
                            scores[65]=np.eye(5,dtype=np.float32)[2]
                        graph=np.zeros((125,784),dtype=np.float32)
                        for epoch in [0,25,50,100]:
                            np.savez_compressed(out/f"epoch{epoch:03d}.npz",labels=labels,roles=roles,
                                f_graph=graph,t_graph=graph,mcr_image=np.zeros(125),
                                f_lr_scores=scores,t_lr_scores=scores,f_logits=scores,t_logits=scores)
        (run/"tasks.json").write_text(json.dumps(tasks))
        digest=hashlib.sha256((run/"tasks.json").read_bytes()).hexdigest()
        (run/"registration.json").write_text(json.dumps({"tasks_sha256":digest}))
        (run/"execution.json").write_text(json.dumps({"status":"running","completed_fits":completed[:-1]}))
        try:
            main(run)
        except AssertionError:
            pass
        else:
            raise AssertionError("Partial execution accepted")
        assert not (run/"analysis.json").exists()
        (run/"execution.json").write_text(json.dumps({"status":"completed","completed_fits":completed}))
        with contextlib.redirect_stdout(io.StringIO()):
            main(run)
        result=json.loads((run/"analysis.json").read_text())
        np.testing.assert_allclose(result["macro_delta_pp"],-2/75*100)
        assert len(result["fit_records"])==128
        assert len(result["paired_comparisons"])==64
        assert len(result["graph_sensitivities"])==64
        for comparison in result["paired_comparisons"]:
            for readout in ["lr_scores","logits"]:
                row=comparison[readout]
                assert row["corrected"]==0 and row["harmed"]==2
                assert row["incremental_harms_matching_joint_expert_wrong_class"]==2
        assert len(result["evidence_sha256"])==128
    print(json.dumps({"status":"passed_synthetic_analysis_integration","checks":["partial_run_rejected","all32fit_files_processed","known_query_harms_counted","wrong_class_overlap_counted","known_macro_effect_recovered","all128checkpoint_files_hashed"],"real_images_read":0,"real_model_predictions_used":0,"GPU_work":False,"fixture_storage":"temporary_deleted"}))


if __name__=="__main__":
    main_check()
