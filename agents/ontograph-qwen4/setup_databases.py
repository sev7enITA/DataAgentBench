"""Restore the sanctioned PostgreSQL and MongoDB datasets into dedicated readers."""

import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time
from urllib.parse import quote

import psycopg
from pymongo import MongoClient

from adapter import ROOT, sources
from run import COHORT


PG_NAME, MONGO_NAME = "ontograph-dab-pg", "ontograph-dab-mongo"
PG_PORT, MONGO_PORT = 15445, 27045
ACCOUNT = "dab_reader"


def docker(*args, **kwargs):
    return subprocess.run(["docker", *args], check=True, **kwargs)


def start(name, image, ports, credentials):
    env_file = ROOT / f"{name}.env"
    if not env_file.exists():
        env_file.write_text("".join(f"{key}={value}\n" for key, value in credentials.items()))
    found = subprocess.run(["docker", "inspect", "-f", "{{index .Config.Labels \"ontograph.task\"}}", name],
                           capture_output=True, text=True)
    if found.returncode == 0:
        if found.stdout.strip() != "dab-2026-12":
            raise RuntimeError(f"Container name {name} is already in use by another task")
        docker("start", name, stdout=subprocess.DEVNULL)
    else:
        docker("run", "-d", "--name", name, "--label", "ontograph.task=dab-2026-12",
               "-p", ports, "--env-file", str(env_file), image, stdout=subprocess.DEVNULL)


def wait_for(*command):
    for _ in range(40):
        state = subprocess.run(["docker", "exec", *command], capture_output=True)
        if state.returncode == 0:
            return
        time.sleep(1)
    raise RuntimeError(f"Database service did not start: {command[0]}")


def configure_pg(stores, passwords, completed):
    start(PG_NAME, "postgres:18.6", f"127.0.0.1:{PG_PORT}:5432", {"POSTGRES_PASSWORD": passwords["pg_admin"]})
    wait_for(PG_NAME, "pg_isready", "-U", "postgres")
    role = f"""DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='{ACCOUNT}')
        THEN CREATE ROLE {ACCOUNT} LOGIN PASSWORD '{passwords["reader"]}'; END IF;
    END $$; ALTER ROLE {ACCOUNT} SET default_transaction_read_only TO on;"""
    docker("exec", "-i", PG_NAME, "psql", "-U", "postgres", "-X", "-v", "ON_ERROR_STOP=1",
           input=role.encode(), stdout=subprocess.DEVNULL)
    for name, spec in sorted(stores.items()):
        stamp = ROOT / f"ready-postgres-{name}"
        if not stamp.exists():
            docker("exec", PG_NAME, "createdb", "-U", "postgres", name)
            with spec["sql_file"].open("rb") as dump:
                docker("exec", "-i", PG_NAME, "psql", "-U", "postgres", "-X", "-v", "ON_ERROR_STOP=1", "-d", name,
                       stdin=dump, stdout=subprocess.DEVNULL)
            grants = f"GRANT CONNECT ON DATABASE \"{name}\" TO {ACCOUNT}; " \
                     f"GRANT USAGE ON SCHEMA public TO {ACCOUNT}; GRANT SELECT ON ALL TABLES IN SCHEMA public TO {ACCOUNT};"
            docker("exec", "-i", PG_NAME, "psql", "-U", "postgres", "-X", "-v", "ON_ERROR_STOP=1", "-d", name,
                   input=grants.encode(), stdout=subprocess.DEVNULL)
            stamp.touch()
        with psycopg.connect(host="127.0.0.1", port=PG_PORT, dbname=name, user=ACCOUNT, password=passwords["reader"]) as connection:
            count = connection.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='public'").fetchone()[0]
            assert count > 0
        completed[name] = count
        print(f"PostgreSQL {name}: {count} accessible tables", flush=True)


def configure_mongo(stores, passwords, completed):
    start(MONGO_NAME, "mongo:8.2.1", f"127.0.0.1:{MONGO_PORT}:27017", {
        "MONGO_INITDB_ROOT_USERNAME": "dab_admin", "MONGO_INITDB_ROOT_PASSWORD": passwords["mongo_admin"],
    })
    wait_for(MONGO_NAME, "mongosh", "--quiet", "--eval", "db.adminCommand({ping: 1})")
    root = f'mongodb://dab_admin:{quote(passwords["mongo_admin"])}@127.0.0.1:{MONGO_PORT}/admin'
    uri = f'mongodb://{ACCOUNT}:{quote(passwords["reader"])}@127.0.0.1:{MONGO_PORT}/admin'
    with MongoClient(root) as admin:
        roles = [{"role": "read", "db": name} for name in sorted(stores)]
        if not admin.admin.command("usersInfo", ACCOUNT)["users"]:
            admin.admin.command("createUser", ACCOUNT, pwd=passwords["reader"], roles=roles)
    for name, spec in sorted(stores.items()):
        stamp = ROOT / f"ready-mongo-{name}"
        if not stamp.exists():
            docker("cp", str(spec["dump_folder"]), f"{MONGO_NAME}:/tmp/dab-{name}")
            docker(
                "exec", MONGO_NAME, "sh", "-c",
                'mongorestore -u "$MONGO_INITDB_ROOT_USERNAME" -p "$MONGO_INITDB_ROOT_PASSWORD" --authenticationDatabase admin "$1"',
                "_", f"/tmp/dab-{name}", stdout=subprocess.DEVNULL,
            )
            stamp.touch()
        with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:
            collections = client[name].list_collection_names()
            assert collections
        completed[name] = len(collections)
        print(f"MongoDB {name}: {len(collections)} accessible collections", flush=True)
    return uri


def main():
    os.umask(0o077)
    target = ROOT / "database-secrets.json"
    if not target.exists():
        target.write_text(json.dumps({key: secrets.token_hex(18) for key in ("pg_admin", "mongo_admin", "reader")}))
    passwords = json.loads(target.read_text())
    stores = {"postgres": {}, "mongo": {}}
    for dataset in COHORT:
        for spec in sources(dataset).values():
            if spec["db_type"] in stores:
                name = spec["db_name"]
                if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
                    raise ValueError(f"Unexpected database name {name}")
                stores[spec["db_type"]][name] = spec
    ready = {}
    configure_pg(stores["postgres"], passwords, ready)
    mongo_uri = configure_mongo(stores["mongo"], passwords, ready)
    (ROOT / "local-databases.json").write_text(json.dumps({
        "postgres": {"host": "127.0.0.1", "port": PG_PORT, "user": ACCOUNT, "password": passwords["reader"]},
        "mongo": mongo_uri,
    }))
    print(f"Prepared {len(ready)} dedicated remote-protocol databases.", flush=True)


if __name__ == "__main__":
    main()
