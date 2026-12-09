"""Seeded synthetic enterprise world = the gold knowledge graph.

Everything here is generated deterministically from structured data (no LLM),
so it is exact ground truth. Documents and benchmark questions are later
rendered *from* this graph.

Node:  {"label", "id", **props}
Edge:  {"type", "src_label", "src", "dst_label", "dst", **props}
Time-varying edges carry valid_from / valid_to (None = still current).
Every node and edge carries tenant_id and access_level.
"""
import json
import random
from datetime import date, timedelta
from pathlib import Path

from backend.knowledge_graph.schema import NODE_ID_PROPS

TENANT = "acme"
AS_OF = date(2026, 12, 9)
HISTORY_START = date(2024, 1, 1)
ACCESS_RANK = {"public": 0, "internal": 1, "confidential": 2}

FIRST = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Rahul", "Karthik", "Rohan", "Arjun", "Sanjay", "Vikram",
         "Ananya", "Diya", "Priya", "Neha", "Kavya", "Meera", "Sneha", "Pooja", "Riya", "Isha",
         "Liam", "Noah", "Emma", "Olivia", "Lucas", "Mia", "Ethan", "Sofia", "Daniel", "Chloe"]
LAST = ["Sharma", "Reddy", "Patel", "Iyer", "Nair", "Gupta", "Khan", "Singh", "Rao", "Menon",
        "Verma", "Das", "Joshi", "Kulkarni", "Mehta", "Bose", "Shah", "Pillai", "Kapoor", "Naidu"]
CITIES = ["Hyderabad", "Bengaluru", "Pune", "Chennai", "Mumbai", "London", "Austin", "Singapore"]
DEPARTMENTS = ["Engineering", "Security", "Finance", "Human Resources", "Operations",
               "Product", "Data Science", "Legal", "Sales", "Customer Support"]
FUNCTIONS = ["Platform", "Payments", "Mobile", "Infrastructure", "Analytics", "Compliance"]
DESIGNATIONS = ["Software Engineer", "Senior Engineer", "Analyst", "Product Manager", "Data Scientist",
                "Security Engineer", "QA Engineer", "DevOps Engineer"]
PROJECT_NAMES = ["Banking Application", "Customer Portal", "Fraud Detection", "Data Lake", "Mobile Wallet",
                 "Loyalty Engine", "Risk Dashboard", "Onboarding Suite", "Billing Revamp", "Support Copilot",
                 "Identity Hub", "Ledger Service", "Notification Center", "Pricing Optimizer", "Audit Tracker",
                 "Partner API", "Document Vault", "Compliance Monitor", "Recommendation Engine", "Chat Gateway",
                 "Reporting Studio", "Inventory Sync", "Payroll Automation", "Learning Portal", "Cloud Migration",
                 "Observability Stack", "Contract Manager", "Analytics Warehouse", "Self-Service Kiosk", "Treasury Hub"]
TECH_NAMES = ["Neo4j", "PostgreSQL", "Kafka", "Redis", "Kubernetes", "Docker", "React", "FastAPI", "Spring Boot",
              "Terraform", "Elasticsearch", "RabbitMQ", "MongoDB", "GraphQL", "gRPC", "Airflow", "Spark",
              "Snowflake", "Grafana", "Prometheus", "Jenkins", "Nginx", "Vault", "OAuth Server", "Keycloak",
              "TensorFlow", "PyTorch", "Flutter", "Angular", "Node.js", "Go Runtime", "Rust Toolkit",
              "Cassandra", "ClickHouse", "dbt", "Istio", "ArgoCD", "OpenTelemetry", "Superset", "MinIO"]
INTERNAL_TECH = ["Payment Gateway", "Auth Service", "Event Bus", "Rules Engine", "Feature Store",
                 "Ledger Core", "Notification Service", "Search Platform", "Reporting Engine", "Data Mesh Layer"]
SYSTEMS = ["Core Banking System", "CRM", "ERP", "Data Warehouse", "Identity Provider", "Payment Switch",
           "Document Store", "Ticketing System", "HR Information System", "Monitoring Platform", "Email Gateway", "Billing System"]
VENDORS = ["Acme Cloud", "Northwind Software", "Globex Systems", "Initech Services", "Umbrella Data", "Hooli Networks"]
POLICY_TITLES = ["Enterprise Security Policy", "Data Retention Policy", "Access Control Policy", "Acceptable Use Policy",
                 "Incident Response Policy", "Vendor Management Policy", "Encryption Standard", "Leave Policy",
                 "Remote Work Policy", "Code Review Standard", "Change Management Policy", "Privacy Policy",
                 "Backup and Recovery Policy", "Password Policy", "Third-Party Risk Policy", "Logging Standard",
                 "Open Source Policy", "Cloud Usage Policy", "Mobile Device Policy", "Procurement Policy",
                 "Business Continuity Policy", "Anti-Fraud Policy", "Data Classification Policy", "API Security Standard",
                 "Secure Development Lifecycle", "Travel Policy", "Expense Policy", "Disaster Recovery Policy",
                 "AI Usage Policy", "Customer Data Policy"]
RISK_TEXT = ["Vendor lock-in", "Key engineer attrition", "Schedule slippage", "Security vulnerability backlog",
             "Regulatory change", "Data quality issues", "Scalability limits", "Budget overrun"]
REQ_TEXT = ["Support single sign-on", "Encrypt data at rest", "99.9% availability", "Audit logging of all changes",
            "Response time under 200 ms", "GDPR-compliant data export", "Role-based access control", "Multi-region failover"]
DECISION_TEXT = ["Adopt {t} as the primary datastore", "Delay launch by one quarter", "Migrate to a managed cloud service",
                 "Freeze scope until security review", "Replace legacy integration with an API", "Add a second engineering team"]


def _rand_date(rng, lo: date, hi: date) -> date:
    return lo + timedelta(days=rng.randint(0, max(0, (hi - lo).days)))


def build_world(seed: int = 42) -> dict:
    rng = random.Random(seed)
    nodes: list[dict] = []
    edges: list[dict] = []
    by_label: dict[str, list[dict]] = {}

    def add_node(label, nid, access="internal", **props):
        n = {"label": label, "id": nid, "tenant_id": TENANT, "access_level": access, **props}
        nodes.append(n)
        by_label.setdefault(label, []).append(n)
        return n

    node_index: dict[str, dict] = {}

    def add_edge(etype, src, dst, valid_from=None, valid_to=None, **props):
        access = max(src["access_level"], dst["access_level"], key=ACCESS_RANK.get)
        e = {"type": etype, "src_label": src["label"], "src": src["id"], "dst_label": dst["label"], "dst": dst["id"],
             "tenant_id": TENANT, "access_level": access}
        if valid_from is not None or valid_to is not None:
            e["valid_from"] = valid_from.isoformat() if valid_from else None
            e["valid_to"] = valid_to.isoformat() if valid_to else None
        e.update(props)
        edges.append(e)
        return e

    # --- departments, teams
    depts = [add_node("Department", f"DEP{i+1:03d}", name=name) for i, name in enumerate(DEPARTMENTS)]
    team_names = [f"{c} {f}" for c in CITIES for f in FUNCTIONS]
    rng.shuffle(team_names)
    team_names.insert(0, "Hyderabad Engineering")  # name used in the overview's motivating example
    teams = []
    for i in range(20):
        t = add_node("Team", f"TEAM{i+1:03d}", name=team_names[i])
        teams.append((t, depts[i % len(depts)]))
        add_edge("PART_OF", t, depts[i % len(depts)], valid_from=HISTORY_START)

    # --- employees
    names = [f"{f} {l}" for f in FIRST for l in LAST]
    rng.shuffle(names)
    employees = []
    team_members: dict[str, list[dict]] = {t["id"]: [] for t, _ in teams}
    for i in range(100):
        team, dept = teams[i % 20]
        access = "confidential" if i < 5 else "internal"
        e = add_node("Employee", f"EMP{i+1:03d}", access=access, name=names[i], designation=rng.choice(DESIGNATIONS))
        employees.append(e)
        joined = _rand_date(rng, HISTORY_START, date(2025, 6, 1))
        add_edge("WORKS_IN", e, dept, valid_from=joined)
        # ~12% transferred: past membership in another team (ended), current in this one
        if rng.random() < 0.12:
            old_team = rng.choice([t for t, _ in teams if t["id"] != team["id"]])
            moved = _rand_date(rng, joined + timedelta(days=60), date(2026, 3, 1))
            add_edge("MEMBER_OF", e, old_team, valid_from=joined, valid_to=moved)
            add_edge("MEMBER_OF", e, team, valid_from=moved)
        else:
            add_edge("MEMBER_OF", e, team, valid_from=joined)
        team_members[team["id"]].append(e)
    for t, dept in teams:
        lead = team_members[t["id"]][0]
        head = next(e for e in employees if e["id"] == f"EMP{depts.index(dept)+1:03d}")
        for m in team_members[t["id"]][1:]:
            add_edge("REPORTS_TO", m, lead, valid_from=HISTORY_START)
        if lead["id"] != head["id"]:
            add_edge("REPORTS_TO", lead, head, valid_from=HISTORY_START)

    # --- technologies, systems, vendors
    techs = []
    for i, name in enumerate(TECH_NAMES):
        techs.append(add_node("Technology", f"TECH{len(techs)+1:03d}", access="public", name=name,
                              version=f"{rng.randint(1, 5)}.{rng.randint(0, 9)}"))
    for i, name in enumerate(INTERNAL_TECH):
        t = add_node("Technology", f"TECH{len(techs)+1:03d}", name=name, version=f"{rng.randint(1, 3)}.{rng.randint(0, 9)}", internal=True)
        techs.append(t)
        add_edge("DEVELOPED_BY", t, teams[0][0] if name == "Payment Gateway" else rng.choice(teams)[0], valid_from=HISTORY_START)
    systems = [add_node("System", f"SYS{i+1:03d}", name=n) for i, n in enumerate(SYSTEMS)]
    vendors = [add_node("Vendor", f"VEN{i+1:03d}", name=n) for i, n in enumerate(VENDORS)]
    for s in systems:
        add_edge("DEVELOPED_BY", s, rng.choice(teams)[0], valid_from=HISTORY_START)
        add_edge("PROVIDES", rng.choice(vendors), s, valid_from=HISTORY_START)

    # --- policies (some versioned)
    policies = []
    for i, title in enumerate(POLICY_TITLES):
        access = "confidential" if "Security" in title or "Fraud" in title else "internal"
        policies.append(add_node("Policy", f"POL{i+1:03d}", access=access, title=title, version="2.0" if i < 6 else "1.0"))
    for i in range(6):  # v1 superseded by v2 of the same title
        old = add_node("Policy", f"POL{len(policies)+1:03d}", access=policies[i]["access_level"],
                       title=policies[i]["title"], version="1.0")
        policies.append(old)
        add_edge("SUPERSEDES", policies[i], old, valid_from=_rand_date(rng, date(2025, 1, 1), date(2025, 9, 1)))

    # --- projects
    projects = []
    current_policies = policies[:30]
    for i, name in enumerate(PROJECT_NAMES):
        status = rng.choices(["active", "completed", "on_hold"], [0.65, 0.2, 0.15])[0]
        access = "confidential" if rng.random() < 0.15 else "internal"
        alias = [f"{''.join(w[0] for w in name.split())}-{101 + i}"]
        if i % 3 == 0:
            alias.append(name.replace("Application", "App").replace("Service", "Svc"))
        p = add_node("Project", f"PRJ{i+1:03d}", access=access, name=name, status=status, aliases=alias)
        projects.append(p)
        start = _rand_date(rng, HISTORY_START, date(2025, 9, 1))
        owner = rng.choice(teams)[0]
        if rng.random() < 0.2:  # ownership transfer
            prev = rng.choice([t for t, _ in teams if t["id"] != owner["id"]])
            moved = _rand_date(rng, start + timedelta(days=90), date(2026, 6, 1))
            add_edge("OWNS", prev, p, valid_from=start, valid_to=moved)
            add_edge("OWNS", owner, p, valid_from=moved)
        else:
            add_edge("OWNS", owner, p, valid_from=start)
        pool = team_members[owner["id"]] + rng.sample(employees, 4)
        mgrs = rng.sample(pool, 2)
        if rng.random() < 0.3:
            moved = _rand_date(rng, start + timedelta(days=90), date(2026, 6, 1))
            add_edge("MANAGES", mgrs[0], p, valid_from=start, valid_to=moved)
            add_edge("MANAGES", mgrs[1], p, valid_from=moved)
        else:
            add_edge("MANAGES", mgrs[0], p, valid_from=start)
        for w in rng.sample(pool, rng.randint(3, 8)):
            ended = rng.random() < 0.2
            vf = _rand_date(rng, start, date(2026, 3, 1))
            add_edge("WORKS_ON", w, p, valid_from=vf,
                     valid_to=_rand_date(rng, vf + timedelta(days=30), AS_OF) if ended else None)
        for t in rng.sample(techs, rng.randint(2, 4)):
            ended = rng.random() < 0.1
            add_edge("USES", p, t, valid_from=start, valid_to=_rand_date(rng, start + timedelta(days=60), AS_OF) if ended else None)
        for s in rng.sample(systems, rng.randint(0, 2)):
            add_edge("DEPENDS_ON", p, s, valid_from=start)
        for pol in rng.sample(current_policies, rng.randint(1, 3)):
            add_edge("GOVERNED_BY", p, pol, valid_from=start)
        for r in rng.sample(REQ_TEXT, 2):
            req = add_node("Requirement", f"REQ{len(by_label.get('Requirement', []))+1:03d}", description=r)
            add_edge("HAS_REQUIREMENT", p, req, valid_from=start)
        if rng.random() < 0.6:
            rk = add_node("Risk", f"RSK{len(by_label.get('Risk', []))+1:03d}", severity=rng.choice(["low", "medium", "high"]),
                          description=rng.choice(RISK_TEXT))
            add_edge("HAS_RISK", p, rk, valid_from=start)

    # --- meetings and decisions
    for i in range(40):
        p = rng.choice(projects)
        d = _rand_date(rng, date(2025, 1, 1), AS_OF)
        m = add_node("Meeting", f"MTG{i+1:03d}", date=d.isoformat(), title=f"{p['name']} steering meeting")
        add_edge("DISCUSSED_IN", p, m, valid_from=d)
        dec = add_node("Decision", f"DEC{i+1:03d}", access=p["access_level"],
                       description=rng.choice(DECISION_TEXT).format(t=rng.choice(techs)["name"]))
        add_edge("PRODUCED", m, dec, valid_from=d)
        add_edge("AFFECTS", dec, p, valid_from=d)
        if rng.random() < 0.5:
            add_edge("INFLUENCED_BY", dec, rng.choice(current_policies), valid_from=d)

    return {"seed": seed, "as_of": AS_OF.isoformat(), "tenant_id": TENANT, "nodes": nodes, "edges": edges}


def validate_world(world: dict) -> None:
    ids = {(n["label"], n["id"]) for n in world["nodes"]}
    assert len(ids) == len(world["nodes"]), "duplicate node ids"
    for n in world["nodes"]:
        assert n["label"] in NODE_ID_PROPS, f"unknown label {n['label']}"
    for e in world["edges"]:
        assert (e["src_label"], e["src"]) in ids and (e["dst_label"], e["dst"]) in ids, f"dangling edge {e}"
        if e.get("valid_from") and e.get("valid_to"):
            assert e["valid_from"] <= e["valid_to"], f"bad validity {e}"


def save_world(world: dict, path: str = "datasets/gold_graph/world.json") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(world, indent=1, sort_keys=True))
    return p


if __name__ == "__main__":
    w = build_world()
    validate_world(w)
    out = save_world(w)
    from collections import Counter
    print(f"{len(w['nodes'])} nodes, {len(w['edges'])} edges -> {out}")
    print(dict(Counter(n["label"] for n in w["nodes"])))
    print(dict(Counter(e["type"] for e in w["edges"])))
