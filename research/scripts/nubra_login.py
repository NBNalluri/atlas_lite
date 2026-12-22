#!/usr/bin/env python3
"""Two-step Nubra login for a non-interactive shell (the SDK itself waits at input() for the SMS OTP).

  data/nubra/venv/bin/python research/scripts/nubra_login.py send          # Nubra texts an OTP to PHONE_NO
  data/nubra/venv/bin/python research/scripts/nubra_login.py verify 123456 # OTP + MPIN -> token store

Uses PHONE_NO and MPIN from nubra_credentials (never printed). The token store (data/nubra/auth_data.db*) is what
InitNubraSdk(env_creds=True) reuses afterwards: it re-verifies the session with the MPIN, no new OTP, until Nubra
expires the session. Calls the SDK's own (private) send / verify functions of nubra-sdk 0.5.7.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nubra_common as nc  # noqa: E402

STATE = nc.NUBRA_DIR / "otp_state.json"


def _client():
    nc.NUBRA_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(nc.NUBRA_DIR)
    nc._load_credentials()
    from nubra_python_sdk.start_sdk import InitNubraSdk

    c = object.__new__(InitNubraSdk)  # no __init__: it would start the interactive login
    c.API_BASE_URL = "https://api.nubra.io"
    c.db_path = InitNubraSdk.TOKEN_STORE
    c.token_data = {}
    c.env_path_login = True
    c._InitNubraSdk__mpin = os.environ.get("MPIN")
    return c


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("send", "verify"):
        raise SystemExit(__doc__)
    phone = None
    c = _client()
    phone = os.environ.get("PHONE_NO")
    if not phone or not os.environ.get("MPIN"):
        raise SystemExit("PHONE_NO / MPIN missing in nubra_credentials")
    if sys.argv[1] == "send":
        device = c._InitNubraSdk__ensure_device_id()
        temp = c._InitNubraSdk__send_otp(phone)
        STATE.write_text(json.dumps({"temp_token": temp, "device": device}))
        print("OTP sent to the registered phone. Next: verify <OTP>")
        return
    otp = sys.argv[2].strip()
    st = json.loads(STATE.read_text())
    c._InitNubraSdk__ensure_device_id()
    auth = c._InitNubraSdk__verify_otp(phone, otp, st["temp_token"], st["device"])
    ok = c._InitNubraSdk__verify__mpin(auth, os.environ["MPIN"])
    STATE.unlink(missing_ok=True)
    print("login OK, session saved" if ok else "OTP accepted but MPIN verification failed")


if __name__ == "__main__":
    main()
