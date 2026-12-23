"""Check the firmware files without a drone.

    python scripts/check_firmware.py                                   # the binaries in this repo
    python scripts/check_firmware.py <level3 binary> <policy folder>   # is this network in this binary?

Only uses the standard library, because firmware/build.sh calls it too.
"""
import hashlib
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHA1 = {
    'firmware/cf2_led_quiet_2025.02.bin': '97a6510d91b6b818122975c8783b03066bb0931e',
    'firmware/cf2_stock_2025.02.bin': 'df285550621fdd59fc2cc3bd47a96a994dc097ae',
    'firmware/level3/cf2_level3_run14.bin': '4e4a23c8455ce7c7c24e28fb86d19d5258c9e8e1',
}


def weights_in_binary(binary, policy):
    """Look for every weight matrix of l3_weights.h, byte for byte, in the binary."""
    data = Path(binary).read_bytes()
    header = (Path(policy) / 'l3_weights.h').read_text()
    found = []
    for name, body in re.findall(r'static const float (l3_[wb]\d)[^=]*= \{(.*?)\};', header, re.S):
        values = [float(v) for v in re.findall(r'(-?[\d.]+(?:e[-+]?\d+)?)f', body)]
        found.append((name, struct.pack(f'<{len(values)}f', *values) in data))
    return found


def main():
    if len(sys.argv) == 3:
        binary, policy = sys.argv[1:]
        parts = weights_in_binary(binary, policy)
        ok = len(parts) == 6 and all(f for _, f in parts)
        print(f'network of {policy} in {Path(binary).name}:', 'yes' if ok else f'NO {parts}')
        return 0 if ok else 1

    bad = 0
    for name, want in SHA1.items():
        got = hashlib.sha1((ROOT / name).read_bytes()).hexdigest()
        print(f"{'ok ' if got == want else 'BAD'} {name}  sha1 {got}")
        bad += got != want
    parts = weights_in_binary(ROOT / 'firmware/level3/cf2_level3_run14.bin', ROOT / 'policies/level3_run14')
    ok = len(parts) == 6 and all(f for _, f in parts)
    print('ok  the run 14 weights are in the level 3 binary' if ok else f'BAD weights: {parts}')
    return 1 if bad or not ok else 0


if __name__ == '__main__':
    sys.exit(main())
