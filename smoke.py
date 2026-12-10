import os
os.environ["MUJOCO_GL"] = "egl"      # 报错就改成 "osmesa"
import os.path as osp
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
bddl = osp.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
env.seed(0)
env.reset()
obs, *_ = env.step([0.0] * 7)
print({k: getattr(v, "shape", type(v)) for k, v in obs.items()})
env.close()
print("RENDER OK")

import os as _os
_os._exit(0)
