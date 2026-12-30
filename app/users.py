"""python -m app.users NAME [--role reviewer]   Create an account, or reset its password and role."""
from __future__ import annotations

import argparse
import getpass
import os

from app.auth import ROLES, AuthStore

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--role", choices=ROLES, default="user")
    args = p.parse_args()
    password = getpass.getpass("Password (10+ characters): ")
    if password != getpass.getpass("Repeat it: "):
        raise SystemExit("The passwords do not match.")
    try:
        AuthStore(os.getenv("AUTH_DB", "auth.db")).add_user(args.name, password, args.role)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(f"Saved {args.name} as {args.role}.")
