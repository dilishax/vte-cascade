"""The archives in frozen/ hold the code that produced every saved result (``vte frozen verify``).

Deviation C10 of Study 3: the released code differs from the code that produced the Study 3, AutoMix and market-map
results only in the text of one console message. Put the original message back into the released archive's copy of
the stage module and check that the package hash, computed as the analysis computes it, equals the hash recorded in
the results files. The original text is stored below as base64 of its exact UTF-8 bytes (521 bytes), so this file
stays ASCII.
"""

import base64
import json
import os

from vte_cascade.registration import frozen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = f"{ROOT}/frozen"
STAGE_MODULE = "vte_cascade/code_api.py"  # module path inside the archives
ORIGINAL_MESSAGE = base64.b64decode(
    "UEFVU0VfTUVTU0FHRV9GQSA9ICgKICAgICLZhdix2K3ZhNmH2ZQgREVWL0NBTCDYqtmF2KfZhSDYtNivINmIINin2KzYsdinINi52YXYr9in"
    "2Ysg2YXYqtmI2YLZgSDYtNivIChTUEVDIDYuMikuXG4iCiAgICAi2K3Yp9mE2Kcg2K/ZiCDZgdin24zZhCBwcmVkaWN0aW9uc19jb2RlX2Fw"
    "cmlvcmkuanNvbiDZiCBwcmVkaWN0aW9uc19jb2RlLmpzb24g2LHYpyAo24zYpyDYr9iz2KrigIzaqdmFIFNIQS0yNTYg2KLZhuKAjNmH2Kcg"
    "2LHYpyDaqdmHINiv2LEgIgogICAgIlNUQVRVUy50eHQg2YbZiNi02KrZhyDYtNiv2YcpINio2YfigIzYt9mI2LEg2LnZhdmI2YXbjCDYr9ix"
    "IE9TRiDYq9io2Kog2qnZhi5cbiIKICAgICLYqNi52K8g2KfYsiDYq9io2KrYjCDYqNinINi02YbYp9iz2YfZlCDYq9io2Kog2KfYr9in2YXZ"
    "hyDYqNiv2Yc6XG4iCiAgICAiICBweXRob24gc2NyaXB0cy9jb2RlX2FwaV90ZXN0LnB5IC0tb3V0IHtvdXR9IC0tcmVnaXN0cmF0aW9uIDzY"
    "tNmG2KfYs9mHLduM2Kct2YTbjNmG2qkt2KvYqNiqPiIKKQo="
)


def manifest() -> dict:
    return {e["file"]: e for e in json.load(open(f"{FROZEN}/MANIFEST.json"))["archives"]}


def original_stage_module(current: bytes) -> bytes:
    """The stage module with the English message block and its one use replaced by the original ones."""
    start = current.index(b"PAUSE_MESSAGE = (")
    end = current.index(b")\n", start) + 2
    restored = current[:start] + ORIGINAL_MESSAGE + current[end:]
    assert restored.count(b"print(PAUSE_MESSAGE.format(") == 1
    return restored.replace(b"print(PAUSE_MESSAGE.format(", b"print(PAUSE_MESSAGE_FA.format(")


def test_every_archive_matches_its_records():
    assert frozen.verify_all(FROZEN, f"{ROOT}/preregistration", f"{ROOT}/results")


def test_released_code_with_original_message_has_the_hash_in_the_results():
    released = frozen.archive_files(f"{FROZEN}/study3_released.tar.gz")
    results = frozen.archive_files(f"{FROZEN}/study3_results.tar.gz")
    package = {n: b for n, b in released.items() if n.startswith("vte_cascade/")}
    restored = original_stage_module(package[STAGE_MODULE])
    assert ORIGINAL_MESSAGE.decode("utf-8").startswith("PAUSE_MESSAGE_FA = (") and restored != package[STAGE_MODULE]
    package[STAGE_MODULE] = restored
    expected = manifest()["study3_results.tar.gz"]["code_hash"]["sha256"]
    assert frozen.code_hash(package, "package", "vte_cascade") == expected
    assert package == {n: b for n, b in results.items() if n.startswith("vte_cascade/")}
