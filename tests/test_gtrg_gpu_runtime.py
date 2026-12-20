"""CPU-only fakes: validate rejection and submission control, not GPU computation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import gtrg_gpu_runtime as gpu
import gtrg_local_night_submit as submitter


def resources():
    return dict(ram_total_bytes=16000*gpu.MIB,ram_available_bytes=6000*gpu.MIB,
                commit_headroom_bytes=12000*gpu.MIB,commit_limit_bytes=32000*gpu.MIB,
                storage_free_bytes=100000*gpu.MIB)


class Tensor:
    def __init__(self,answer): self.answer=answer
    def __add__(self,other): return self
    def __mul__(self,other): return self
    def __matmul__(self,other): return self
    def sum(self): return self
    def item(self): return self.answer


class ProbeTests(unittest.TestCase):
    def fake(self,root,*,cuda="12.6",arches=("sm_60","sm_70"),cap=(6,1)):
        return SimpleNamespace(__version__="2.13.0+cu126",__file__=str(root/"Lib/site-packages/torch/__init__.py"),
            version=SimpleNamespace(cuda=cuda),float32="float32",
            cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,get_device_name=lambda i:"GTX 1070",
                get_device_capability=lambda i:cap,get_arch_list=lambda:list(arches),
                mem_get_info=lambda i:(7000*gpu.MIB,8192*gpu.MIB),synchronize=Mock()),
            inference_mode=nullcontext,arange=Mock(return_value=Tensor(272)),ones=Mock(return_value=Tensor(512)))

    def test_supported_pascal_sm60_runs_tiny_probe(self):
        with tempfile.TemporaryDirectory() as root:
            t=self.fake(Path(root))
            r=gpu.probe(t,resources(),embedded_root=root)
            self.assertEqual(r["status"],"passed")
            self.assertEqual(r["capability"],[6,1])
            t.cuda.synchronize.assert_called_once_with(0)

    def test_cuda13_pascal_blocks_before_any_kernel(self):
        with tempfile.TemporaryDirectory() as root:
            t=self.fake(Path(root),cuda="13.0",arches=("sm_60",))
            r=gpu.probe(t,resources(),embedded_root=root)
            self.assertEqual(r["status"],"failed")
            self.assertTrue(any("pre-Turing" in f for f in r["failures"]))
            t.arange.assert_not_called()

    def test_missing_native_arch_and_bad_gpu_resources_block(self):
        with tempfile.TemporaryDirectory() as root:
            t=self.fake(Path(root),arches=("sm_70","compute_60"))
            self.assertEqual(gpu.probe(t,resources(),embedded_root=root)["status"],"failed")
            t=self.fake(Path(root))
            t.cuda.mem_get_info=lambda i:(16*gpu.MIB,8192*gpu.MIB)
            self.assertEqual(gpu.probe(t,resources(),embedded_root=root)["status"],"failed")
            t.arange.assert_not_called()

    def test_arch_minor_direction_and_specialized_names(self):
        self.assertTrue(gpu.native_arch_supported((6,1),["sm_60"]))
        self.assertFalse(gpu.native_arch_supported((6,0),["sm_61"]))
        self.assertFalse(gpu.native_arch_supported((6,1),["sm_50","sm_70"]))
        self.assertFalse(gpu.native_arch_supported((9,0),["sm_90a"]))
        self.assertTrue(gpu.native_arch_supported((10,0),["sm_100"]))

    def test_wrong_tensor_result_fails(self):
        with tempfile.TemporaryDirectory() as root:
            t=self.fake(Path(root))
            t.ones.return_value=Tensor(511)
            self.assertEqual(gpu.probe(t,resources(),embedded_root=root)["status"],"failed")

    def test_memory_pressure_and_wrong_torch_location_fail(self):
        with tempfile.TemporaryDirectory() as root:
            t=self.fake(Path(root))
            r=resources();r["commit_headroom_bytes"]=1
            self.assertEqual(gpu.probe(t,r,embedded_root=root)["status"],"failed")
            t.arange.assert_not_called()
            self.assertEqual(gpu.probe(t,resources(),embedded_root=Path(root)/"other")["status"],"failed")

    def test_unavailable_or_multiple_gpu_fails(self):
        with tempfile.TemporaryDirectory() as root:
            t=self.fake(Path(root))
            t.cuda.is_available=lambda:False
            self.assertEqual(gpu.probe(t,resources(),embedded_root=root)["status"],"failed")
            t.cuda.is_available=lambda:True
            t.cuda.device_count=lambda:2
            self.assertEqual(gpu.probe(t,resources(),embedded_root=root)["status"],"failed")
            t.arange.assert_not_called()

    def test_native_crash_returncode_and_timeout_stop_parent(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            report=root/"gpu.json"
            with patch.object(gpu.subprocess,"run",return_value=SimpleNamespace(returncode=0xC0000005)):
                with self.assertRaisesRegex(RuntimeError,"C0000005"):
                    gpu.run_gpu_gate(root/"python.exe",root,report)
            self.assertFalse(report.exists())
            with patch.object(gpu.subprocess,"run",side_effect=subprocess.TimeoutExpired("mock",1)):
                with self.assertRaisesRegex(RuntimeError,"timed out"):
                    gpu.run_gpu_gate(root/"python.exe",root,root/"timeout.json")

    def test_success_exit_without_valid_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.object(gpu.subprocess,"run",return_value=SimpleNamespace(returncode=0)):
                with self.assertRaisesRegex(RuntimeError,"valid receipt"):
                    gpu.run_gpu_gate(root/"python.exe",root,root/"gpu.json")

    def test_pass_receipt_and_returncode_both_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            report=root/"gpu.json"
            data=dict(version=1,status="passed",failures=[],smoke_test="elementwise_and_matrix_float32")
            def child(*args,**kwargs):
                report.write_text(json.dumps(data))
                return SimpleNamespace(returncode=0)
            with patch.object(gpu.subprocess,"run",side_effect=child):
                self.assertEqual(gpu.run_gpu_gate(root/"python.exe",root,report),data)
                with self.assertRaisesRegex(ValueError,"already attempted"):
                    gpu.run_gpu_gate(root/"python.exe",root,report)


class SubmitTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.identity=dict(torch_version="2.13.0+cu126",torch_cuda="12.6",python_version="3.12.10",
                           device_name="NVIDIA GeForce GTX 1070",capability=[6,1],compiled_arches=["sm_60"])
        self.graph={"1":{"class_type":"AAOInputs","inputs":{}}}
        self.validate=Mock(return_value=(self.graph,self.identity))
        self.gate=Mock(return_value=dict(self.identity))
        self.ollama_check=Mock()
        self.calls=[]
        self.stats=dict(system=dict(pytorch_version=self.identity["torch_version"],python_version="3.12.10 (mock)"),
                        devices=[dict(name="cuda:0 NVIDIA GeForce GTX 1070 : native",type="cuda",index=0)])
        self.queue=dict(queue_running=[],queue_pending=[])

    def call(self,path,body=None):
        self.calls.append(path)
        if path=="/queue": return self.queue
        if path=="/system_stats": return self.stats
        if path=="/prompt": return {"prompt_id":"mock-id"}
        raise AssertionError(path)

    def run_submit(self,**kwargs):
        return submitter.submit(self.root,self.root,call=kwargs.get("call",self.call),gate=self.gate,validate=self.validate,ollama_check=self.ollama_check)

    def test_good_gate_posts_once_and_marker_blocks_repeat(self):
        self.assertEqual(self.run_submit(),"mock-id")
        self.assertEqual(self.calls.count("/prompt"),1)
        with self.assertRaisesRegex(RuntimeError,"already attempted"):
            self.run_submit()
        self.assertEqual(self.calls.count("/prompt"),1)

    def test_ollama_missing_blocks_before_render_and_gpu(self):
        self.ollama_check.side_effect=RuntimeError("Ollama offline")
        with self.assertRaisesRegex(RuntimeError,"Ollama offline"):
            self.run_submit()
        self.gate.assert_not_called()
        self.assertNotIn("/prompt",self.calls)
        self.assertFalse((self.root/"submit_attempt.json").exists())

    def test_ollama_goes_offline_after_gpu_probe_blocks_post(self):
        self.ollama_check.side_effect=[None,RuntimeError("Ollama offline")]
        with self.assertRaisesRegex(RuntimeError,"Ollama offline"):
            self.run_submit()
        self.gate.assert_called_once()
        self.assertNotIn("/prompt",self.calls)

    def test_queue_busy_blocks_before_gpu_probe(self):
        self.queue["queue_running"]=[["job"]]
        with self.assertRaisesRegex(RuntimeError,"queue"):
            self.run_submit()
        self.gate.assert_not_called()
        self.assertNotIn("/prompt",self.calls)

    def test_runtime_mismatch_or_native_failure_never_posts(self):
        self.stats["system"]["pytorch_version"]="2.13.0+cu130"
        with self.assertRaisesRegex(RuntimeError,"PyTorch"):
            self.run_submit()
        self.assertNotIn("/prompt",self.calls)
        self.stats["system"]["pytorch_version"]=self.identity["torch_version"]
        self.gate.side_effect=RuntimeError("probe crash")
        with self.assertRaisesRegex(RuntimeError,"probe crash"):
            self.run_submit()
        self.assertNotIn("/prompt",self.calls)

    def test_runtime_change_after_preflight_blocks(self):
        self.gate.return_value=dict(self.identity,torch_cuda="13.0")
        with self.assertRaisesRegex(RuntimeError,"Runtime changed"):
            self.run_submit()
        self.assertNotIn("/prompt",self.calls)

    def test_queue_occupied_after_probe_blocks(self):
        def gate(*args):
            self.queue["queue_pending"]=[["another job"]]
            return dict(self.identity)
        self.gate.side_effect=gate
        with self.assertRaisesRegex(RuntimeError,"queue"):
            self.run_submit()
        self.assertNotIn("/prompt",self.calls)

    def test_ambiguous_submission_no_retry(self):
        def call(path,body=None):
            if path=="/prompt":
                self.calls.append(path)
                raise TimeoutError("mock lost response")
            return self.call(path,body)
        with self.assertRaises(TimeoutError):
            self.run_submit(call=call)
        self.assertTrue((self.root/"submit_attempt.json").is_file())
        with self.assertRaisesRegex(RuntimeError,"already attempted"):
            self.run_submit()
        self.assertEqual(self.calls.count("/prompt"),1)

    def test_old_preflight_cannot_pass(self):
        (self.root/"preflight_pass.json").write_text(json.dumps({"status":"passed"}))
        with self.assertRaisesRegex(ValueError,"Legacy"):
            submitter.validate_prepared(self.root,self.root)


if __name__=="__main__":
    unittest.main()
