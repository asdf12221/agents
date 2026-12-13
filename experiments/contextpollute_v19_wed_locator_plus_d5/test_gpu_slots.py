"""CPU-only scheduler regression test. Uses private locks, no real devices."""
import os
import subprocess as sp
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gpu_slots as g

def test():
    assert g.GPUS==(0,1,2,3) and g.MAX_WORKERS==4
    with TemporaryDirectory() as tmp:
        before=Path.cwd()
        os.chdir(tmp)
        try:
            Path("results").mkdir()
            held=[g.reserve(i) for i in [0,1,2,3]]
            assert all(held)
            assert all(g.reserve(i) is None for i in (4,5,6,7,8))
            code="import gpu_slots as g; assert g.reserve(3) is None"
            sp.run([sys.executable,"-c",code],env=dict(os.environ,PYTHONPATH=str(Path(g.__file__).parent)),check=True)
            g.release(held.pop())
            assert g.reserve(2) is None
            with patch.object(g,"available",return_value={2:24564,3:24000}),patch.object(g.sp,"check_output",return_value="123\n"):
                assert not g.idle(3)
            with patch.object(g,"available",return_value={0:24564,2:14000,3:24000,7:24564}),patch.object(g.sp,"check_output",return_value=""),patch.object(g,"POLL",0.05):
                assert not g.idle(7) and not g.idle(2) and g.idle(3)
                code="import os; print(os.getenv('CUDA_VISIBLE_DEVICES'),os.getenv('GPU_IDS'),os.getenv('BFCL_BASE_PORT'))"
                g.schedule([("mock",[sys.executable,"-c",code],Path("mock.log"),{})])
                assert "3 3 18283" in Path("mock.log").read_text()
            for x in held:
                g.release(x)
            print("PASS GPU 0-3 only, cross-process cap 4, compute process exclusion and GPU 3 dispatch")
        finally:
            os.chdir(before)

if __name__=="__main__":
    test()
