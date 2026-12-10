"""Optional local build with installed Python/NumPy headers, no package downloads."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path('native/build'))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    compiler = shlex.split(sysconfig.get_config_var('CXX') or 'c++')
    target = args.out_dir / ('celltwin_native' + sysconfig.get_config_var('EXT_SUFFIX'))
    command = compiler + ['-std=c++11', '-O3', '-ffp-contract=off', '-fno-fast-math',
        '-shared', '-fPIC', '-I' + sysconfig.get_paths()['include'], '-I' + np.get_include(),
        str(Path(__file__).with_name('carve.cpp')), '-o', str(target)]
    if sys.platform == 'darwin':
        command += ['-undefined', 'dynamic_lookup']
    subprocess.run(command, check=True)
    info = {'command': command, 'compiler': subprocess.check_output(
        compiler + ['--version'], text=True), 'python': sys.version, 'numpy': np.__version__}
    (args.out_dir / 'build.json').write_text(json.dumps(info, indent=2) + '\n')
    print(target)


if __name__ == '__main__':
    main()
