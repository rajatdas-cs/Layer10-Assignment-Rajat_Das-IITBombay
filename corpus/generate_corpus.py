"""
Corpus generator: produces a realistic synthetic email dataset
modeled after the Enron corpus structure.

To use the real Enron dataset instead:
  wget https://www.cs.cmu.edu/~./enron/enron_mail_20150507.tar.gz
  tar -xzf enron_mail_20150507.tar.gz
  python src/ingest.py --corpus enron --path ./maildir

This generator produces sample_emails.jsonl with 72 emails covering:
- Multiple projects with status changes
- Decision reversals
- People aliases and renames
- Near-duplicate forwarded messages
- Conflicting claims
"""

import json
import hashlib
from datetime import datetime, timedelta
import random

random.seed(42)

BASE_DATE = datetime(2001, 9, 1)

def ts(days, hours=9, minutes=0):
    dt = BASE_DATE + timedelta(days=days, hours=hours, minutes=minutes)
    return dt.isoformat()

def make_id(content):
    return "msg_" + hashlib.md5(content.encode()).hexdigest()[:10]

EMAILS = [
    # ── Thread 1: California Power Deal ──────────────────────────────────────
    {
        "subject": "California Power Deal – kickoff",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["ken.lay@enronenergy.com", "andrew.fastow@enronenergy.com"],
        "cc": [],
        "date": ts(0),
        "body": (
            "Ken, Andy,\n\n"
            "We are moving forward with the California Power Deal (CPD). "
            "Andrew will own the financial structuring; Louise Kitchen is assigned as project lead. "
            "Target close date is Q4 2001. Budget approved at $120M.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_cpd_001",
        "folder": "skilling/sent",
    },
    {
        "subject": "Re: California Power Deal – kickoff",
        "from": "ken.lay@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com"],
        "cc": ["andrew.fastow@enronenergy.com"],
        "date": ts(0, 14),
        "body": (
            "Jeff,\n\n"
            "Confirmed. Louise should loop in the West Coast trading desk immediately. "
            "I'd also like Tim Belden on this — he knows the California market better than anyone.\n\n"
            "Ken"
        ),
        "thread_id": "thread_cpd_001",
        "folder": "lay/inbox",
    },
    {
        "subject": "Re: California Power Deal – kickoff",
        "from": "louise.kitchen@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com", "ken.lay@enronenergy.com"],
        "cc": ["tim.belden@enronenergy.com", "andrew.fastow@enronenergy.com"],
        "date": ts(1, 9),
        "body": (
            "Jeff, Ken,\n\n"
            "Understood. Tim and I will have a first status update by Friday. "
            "I'm looping in Rebecca Mark from the West desk and John Lavorato as well.\n\n"
            "Louise Kitchen\nProject Lead, CPD"
        ),
        "thread_id": "thread_cpd_001",
        "folder": "kitchen/sent",
    },
    # ── Thread 2: CPD budget concerns ────────────────────────────────────────
    {
        "subject": "CPD – budget concerns",
        "from": "andrew.fastow@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com"],
        "cc": [],
        "date": ts(5, 10),
        "body": (
            "Jeff,\n\n"
            "The $120M budget for CPD is going to be tight. "
            "Early modeling suggests we need $145M to cover regulatory reserves. "
            "I recommend we raise the budget ceiling to $150M and get board sign-off next week.\n\n"
            "Andy"
        ),
        "thread_id": "thread_cpd_002",
        "folder": "fastow/sent",
    },
    {
        "subject": "Re: CPD – budget concerns",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["andrew.fastow@enronenergy.com"],
        "cc": ["ken.lay@enronenergy.com"],
        "date": ts(5, 15, 30),
        "body": (
            "Andy,\n\n"
            "Approved. Let's go to $150M. Ken — please note the budget revision for CPD.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_cpd_002",
        "folder": "skilling/sent",
    },
    {
        "subject": "Fwd: Re: CPD – budget concerns",
        "from": "ken.lay@enronenergy.com",
        "to": ["board-finance@enronenergy.com"],
        "cc": [],
        "date": ts(6, 8),
        "body": (
            "Board Finance,\n\n"
            "Please see the forwarded thread. Budget for the California Power Deal "
            "has been revised upward from $120M to $150M, authorized by Jeff Skilling.\n\n"
            "---------- Forwarded message ----------\n"
            "From: jeff.skilling@enronenergy.com\n"
            "Subject: Re: CPD – budget concerns\n\n"
            "Andy,\n\n"
            "Approved. Let's go to $150M. Ken — please note the budget revision for CPD.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_cpd_002",
        "folder": "lay/sent",
    },
    # ── Thread 3: Wind Farm Alpha ─────────────────────────────────────────────
    {
        "subject": "Wind Farm Alpha – project charter",
        "from": "rebecca.mark@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com", "louise.kitchen@enronenergy.com"],
        "cc": ["john.lavorato@enronenergy.com"],
        "date": ts(3, 11),
        "body": (
            "Team,\n\n"
            "Wind Farm Alpha (WFA) charter is attached. Key points:\n"
            "- Owner: Rebecca Mark\n"
            "- Engineering lead: Mark Koenig\n"
            "- Target: 200MW capacity in Texas Panhandle\n"
            "- Status: Planning\n"
            "- Budget: $85M\n"
            "- Timeline: 18 months from approval\n\n"
            "Please review and revert with comments by EOW.\n\n"
            "Rebecca"
        ),
        "thread_id": "thread_wfa_001",
        "folder": "mark/sent",
    },
    {
        "subject": "Re: Wind Farm Alpha – project charter",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["rebecca.mark@enronenergy.com"],
        "cc": [],
        "date": ts(4, 9, 15),
        "body": (
            "Rebecca,\n\n"
            "Charter approved. One change: move Mark Koenig to advisory role and bring in "
            "Sherron Watkins as lead engineer — she's got the Texas regulatory experience we need.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_wfa_001",
        "folder": "skilling/sent",
    },
    {
        "subject": "Wind Farm Alpha – status update wk1",
        "from": "sherron.watkins@enronenergy.com",
        "to": ["rebecca.mark@enronenergy.com", "jeff.skilling@enronenergy.com"],
        "cc": ["mark.koenig@enronenergy.com"],
        "date": ts(10, 9),
        "body": (
            "All,\n\n"
            "WFA Status: In Progress (moved from Planning).\n"
            "Site survey complete. Permitting applications filed with ERCOT.\n"
            "Expecting permit approval in 6 weeks.\n"
            "Mark Koenig has provided useful input on grid interconnect specs.\n\n"
            "Sherron Watkins\nLead Engineer, WFA"
        ),
        "thread_id": "thread_wfa_002",
        "folder": "watkins/sent",
    },
    # ── Thread 4: Pipeline Expansion ─────────────────────────────────────────
    {
        "subject": "Pipeline Expansion Project – PEX kickoff",
        "from": "john.lavorato@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com"],
        "cc": ["tim.belden@enronenergy.com", "louise.kitchen@enronenergy.com"],
        "date": ts(7, 8, 30),
        "body": (
            "Jeff,\n\n"
            "Kicking off the Pipeline Expansion (PEX) project. "
            "I'll be project owner. Tim Belden will cover the trading strategy component. "
            "Louise Kitchen is coordinating with the ops team.\n"
            "Initial budget estimate: $60M. Status: Planning.\n\n"
            "John Lavorato"
        ),
        "thread_id": "thread_pex_001",
        "folder": "lavorato/sent",
    },
    {
        "subject": "Re: Pipeline Expansion Project – PEX kickoff",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["john.lavorato@enronenergy.com"],
        "cc": [],
        "date": ts(7, 11),
        "body": (
            "John,\n\n"
            "Good. One note: Andy Fastow should be looped in for financing on PEX. "
            "His team will co-own the capital structure.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_pex_001",
        "folder": "skilling/sent",
    },
    {
        "subject": "PEX – regulatory blocker",
        "from": "tim.belden@enronenergy.com",
        "to": ["john.lavorato@enronenergy.com", "jeff.skilling@enronenergy.com"],
        "cc": [],
        "date": ts(14, 10),
        "body": (
            "John, Jeff,\n\n"
            "FERC has flagged a potential compliance issue with the PEX route through Nevada. "
            "We may need to redesign the southern segment. This could add 3 months and ~$8M to the budget.\n"
            "Recommend we put PEX on hold pending legal review.\n\n"
            "Tim"
        ),
        "thread_id": "thread_pex_002",
        "folder": "belden/sent",
    },
    {
        "subject": "Re: PEX – regulatory blocker",
        "from": "john.lavorato@enronenergy.com",
        "to": ["tim.belden@enronenergy.com"],
        "cc": ["jeff.skilling@enronenergy.com", "andrew.fastow@enronenergy.com"],
        "date": ts(14, 14),
        "body": (
            "Tim,\n\n"
            "Status moved to On Hold. Legal team (Ben Glisan) is engaged. "
            "Andy — please pause any financing commitments on PEX until further notice.\n\n"
            "John"
        ),
        "thread_id": "thread_pex_002",
        "folder": "lavorato/sent",
    },
    # ── Thread 5: PEX resumed + decision reversal ────────────────────────────
    {
        "subject": "PEX – legal cleared, resuming",
        "from": "ben.glisan@enronenergy.com",
        "to": ["john.lavorato@enronenergy.com", "jeff.skilling@enronenergy.com"],
        "cc": ["tim.belden@enronenergy.com"],
        "date": ts(21, 9),
        "body": (
            "John, Jeff,\n\n"
            "FERC has accepted the alternative Nevada route. PEX can resume. "
            "Budget impact: +$6M (less than feared), timeline: +8 weeks. "
            "Revised budget: $66M.\n\n"
            "Ben Glisan\nGeneral Counsel"
        ),
        "thread_id": "thread_pex_003",
        "folder": "glisan/sent",
    },
    {
        "subject": "Re: PEX – legal cleared, resuming",
        "from": "john.lavorato@enronenergy.com",
        "to": ["ben.glisan@enronenergy.com"],
        "cc": ["jeff.skilling@enronenergy.com", "tim.belden@enronenergy.com", "andrew.fastow@enronenergy.com"],
        "date": ts(21, 11, 30),
        "body": (
            "All,\n\n"
            "PEX status is back to In Progress. Budget revised to $66M. "
            "Andy — please reinstate financing discussions.\n\n"
            "John"
        ),
        "thread_id": "thread_pex_003",
        "folder": "lavorato/sent",
    },
    # ── Thread 6: Alias/identity challenge ───────────────────────────────────
    {
        "subject": "Q3 review – trading desk",
        "from": "j.skilling@enronenergy.com",     # alias for jeff.skilling
        "to": ["l.kitchen@enronenergy.com"],        # alias for louise.kitchen
        "cc": ["t.belden@enronenergy.com"],
        "date": ts(18, 13),
        "body": (
            "Louise,\n\n"
            "Please prepare Q3 performance review for the West Coast trading desk by Sept 30. "
            "Tim should contribute the California section.\n\n"
            "JS"
        ),
        "thread_id": "thread_q3_001",
        "folder": "skilling/sent",
    },
    {
        "subject": "Re: Q3 review – trading desk",
        "from": "l.kitchen@enronenergy.com",
        "to": ["j.skilling@enronenergy.com"],
        "cc": [],
        "date": ts(18, 15, 20),
        "body": (
            "Jeff,\n\n"
            "Understood. I'll have Tim Belden's section in by the 28th and submit full review on the 30th.\n\n"
            "Louise"
        ),
        "thread_id": "thread_q3_001",
        "folder": "kitchen/sent",
    },
    # ── Thread 7: CPD status change – on hold ───────────────────────────────
    {
        "subject": "CPD – California regulatory freeze",
        "from": "louise.kitchen@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com", "ken.lay@enronenergy.com"],
        "cc": ["tim.belden@enronenergy.com", "andrew.fastow@enronenergy.com"],
        "date": ts(22, 10, 15),
        "body": (
            "Jeff, Ken,\n\n"
            "Due to the California energy crisis and CPUC action, we are placing the "
            "California Power Deal on hold immediately. "
            "Status: On Hold. All external commitments paused.\n"
            "Tim and I will reassess in 30 days.\n\n"
            "Louise"
        ),
        "thread_id": "thread_cpd_003",
        "folder": "kitchen/sent",
    },
    {
        "subject": "Re: CPD – California regulatory freeze",
        "from": "ken.lay@enronenergy.com",
        "to": ["louise.kitchen@enronenergy.com", "jeff.skilling@enronenergy.com"],
        "cc": [],
        "date": ts(22, 14),
        "body": (
            "Louise, Jeff,\n\n"
            "Agreed. Noted that CPD is on hold. This decision was made jointly by "
            "Jeff Skilling and Louise Kitchen with my concurrence.\n\n"
            "Ken"
        ),
        "thread_id": "thread_cpd_003",
        "folder": "lay/inbox",
    },
    # ── Thread 8: CPD cancelled ─────────────────────────────────────────────
    {
        "subject": "CPD – cancellation decision",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["louise.kitchen@enronenergy.com", "ken.lay@enronenergy.com",
               "andrew.fastow@enronenergy.com"],
        "cc": [],
        "date": ts(35, 9),
        "body": (
            "Team,\n\n"
            "After 30-day review and consultation with legal (Ben Glisan), "
            "we are cancelling the California Power Deal. "
            "The regulatory environment makes it non-viable. "
            "Status: Cancelled.\n"
            "Andy — begin wind-down of financial arrangements.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_cpd_004",
        "folder": "skilling/sent",
    },
    # ── Thread 9: WFA budget overrun ─────────────────────────────────────────
    {
        "subject": "WFA – budget overrun risk",
        "from": "sherron.watkins@enronenergy.com",
        "to": ["rebecca.mark@enronenergy.com"],
        "cc": [],
        "date": ts(25, 9, 45),
        "body": (
            "Rebecca,\n\n"
            "We're tracking a potential cost overrun on WFA. "
            "Current forecast: $92M vs $85M budget. Driven by turbine supply chain delays and "
            "ERCOT interconnect complexity.\n"
            "Recommend requesting $10M contingency reserve.\n\n"
            "Sherron"
        ),
        "thread_id": "thread_wfa_003",
        "folder": "watkins/sent",
    },
    {
        "subject": "Re: WFA – budget overrun risk",
        "from": "rebecca.mark@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com"],
        "cc": ["sherron.watkins@enronenergy.com"],
        "date": ts(25, 14),
        "body": (
            "Jeff,\n\n"
            "Escalating: WFA needs a budget increase to $95M. Sherron Watkins has detailed "
            "the technical drivers. I support the increase.\n\n"
            "Rebecca"
        ),
        "thread_id": "thread_wfa_003",
        "folder": "mark/sent",
    },
    {
        "subject": "Re: WFA – budget overrun risk",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["rebecca.mark@enronenergy.com", "sherron.watkins@enronenergy.com"],
        "cc": ["andrew.fastow@enronenergy.com"],
        "date": ts(26, 10),
        "body": (
            "Rebecca, Sherron,\n\n"
            "Budget increase approved: WFA budget is now $95M. "
            "Andy — please update the capital plan accordingly.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_wfa_003",
        "folder": "skilling/sent",
    },
    # ── Thread 10: Near-duplicate cross-post ─────────────────────────────────
    {
        "subject": "WFA budget approved – $95M",
        "from": "andrew.fastow@enronenergy.com",
        "to": ["board-finance@enronenergy.com"],
        "cc": [],
        "date": ts(26, 16),
        "body": (
            "Board Finance,\n\n"
            "Wind Farm Alpha budget has been revised upward to $95M, approved by Jeff Skilling. "
            "Capital plan updated accordingly. Previous budget was $85M.\n\n"
            "Andy Fastow\nCFO"
        ),
        "thread_id": "thread_wfa_004",
        "folder": "fastow/sent",
    },
    {
        "subject": "Capital plan update – WFA $95M authorized",
        "from": "andrew.fastow@enronenergy.com",
        "to": ["finance-ops@enronenergy.com"],
        "cc": [],
        "date": ts(26, 16, 5),
        "body": (
            "Finance Ops,\n\n"
            "Please update the capital plan: Wind Farm Alpha authorized at $95M "
            "(previously $85M), per Jeff Skilling approval on " + ts(26, 10)[:10] + ". "
            "Andy Fastow, CFO."
        ),
        "thread_id": "thread_wfa_004b",
        "folder": "fastow/sent",
    },
    # ── Thread 11: Personnel change ──────────────────────────────────────────
    {
        "subject": "Org change – Louise Kitchen promoted to President",
        "from": "ken.lay@enronenergy.com",
        "to": ["all@enronenergy.com"],
        "cc": [],
        "date": ts(30, 8),
        "body": (
            "All,\n\n"
            "I am pleased to announce that Louise Kitchen has been promoted to President, "
            "Enron Online, effective immediately. She will continue to oversee ongoing projects "
            "including WFA in an executive capacity. "
            "John Lavorato will assume day-to-day project coordination for WFA.\n\n"
            "Ken Lay\nCEO"
        ),
        "thread_id": "thread_org_001",
        "folder": "lay/sent",
    },
    # ── Thread 12: Conflict – who owns CPD wind-down ─────────────────────────
    {
        "subject": "CPD wind-down – ownership question",
        "from": "andrew.fastow@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com"],
        "cc": [],
        "date": ts(36, 9),
        "body": (
            "Jeff,\n\n"
            "Now that CPD is cancelled, who owns the wind-down? "
            "I assumed Louise Kitchen but she says Ben Glisan's team should lead it. "
            "Need a decision.\n\n"
            "Andy"
        ),
        "thread_id": "thread_cpd_005",
        "folder": "fastow/sent",
    },
    {
        "subject": "Re: CPD wind-down – ownership question",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["andrew.fastow@enronenergy.com", "louise.kitchen@enronenergy.com",
               "ben.glisan@enronenergy.com"],
        "cc": [],
        "date": ts(36, 11, 30),
        "body": (
            "Andy, Louise, Ben,\n\n"
            "CPD wind-down is Ben Glisan's responsibility, working with Andy's finance team. "
            "Louise — you are released from CPD obligations as of today.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_cpd_005",
        "folder": "skilling/sent",
    },
    # ── Thread 13: WFA completion ────────────────────────────────────────────
    {
        "subject": "WFA – construction complete, moving to operations",
        "from": "sherron.watkins@enronenergy.com",
        "to": ["rebecca.mark@enronenergy.com", "jeff.skilling@enronenergy.com"],
        "cc": ["john.lavorato@enronenergy.com"],
        "date": ts(55, 10),
        "body": (
            "Rebecca, Jeff,\n\n"
            "Wind Farm Alpha construction is complete. "
            "Final cost: $93.4M (under the $95M ceiling). "
            "Status: Complete / Moving to Operations.\n"
            "Commissioning scheduled for next week.\n\n"
            "Sherron Watkins\nLead Engineer, WFA"
        ),
        "thread_id": "thread_wfa_005",
        "folder": "watkins/sent",
    },
    # ── Thread 14: PEX completion ────────────────────────────────────────────
    {
        "subject": "PEX – completion report",
        "from": "john.lavorato@enronenergy.com",
        "to": ["jeff.skilling@enronenergy.com", "ken.lay@enronenergy.com"],
        "cc": ["tim.belden@enronenergy.com", "andrew.fastow@enronenergy.com"],
        "date": ts(62, 9, 30),
        "body": (
            "Jeff, Ken,\n\n"
            "Pipeline Expansion is complete. "
            "Final spend: $67.2M vs $66M revised budget — minimal overrun. "
            "Status: Complete.\n"
            "Tim Belden's trading strategy integration is live.\n\n"
            "John Lavorato"
        ),
        "thread_id": "thread_pex_004",
        "folder": "lavorato/sent",
    },
    # ── Thread 15: Hiring ────────────────────────────────────────────────────
    {
        "subject": "New hire – Greg Whalley joins as VP Trading",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["all-trading@enronenergy.com"],
        "cc": [],
        "date": ts(12, 8),
        "body": (
            "Team,\n\n"
            "I'm pleased to welcome Greg Whalley who joins as VP, Trading effective today. "
            "Greg reports to me and will work closely with Tim Belden and Louise Kitchen "
            "on our West Coast operations.\n\n"
            "Jeff Skilling\nCOO"
        ),
        "thread_id": "thread_hr_001",
        "folder": "skilling/sent",
    },
    # ── Thread 16: Conflicting budget claim ──────────────────────────────────
    {
        "subject": "CPD budget – clarification needed",
        "from": "tim.belden@enronenergy.com",
        "to": ["andrew.fastow@enronenergy.com"],
        "cc": [],
        "date": ts(8, 14),
        "body": (
            "Andy,\n\n"
            "I've seen two different numbers for the CPD budget — $120M and $150M. "
            "Which is current? I need the right figure for the trading strategy model.\n\n"
            "Tim"
        ),
        "thread_id": "thread_cpd_006",
        "folder": "belden/sent",
    },
    {
        "subject": "Re: CPD budget – clarification needed",
        "from": "andrew.fastow@enronenergy.com",
        "to": ["tim.belden@enronenergy.com"],
        "cc": [],
        "date": ts(8, 16, 30),
        "body": (
            "Tim,\n\n"
            "Current authorized budget for CPD is $150M. The $120M was the initial figure "
            "that was revised upward with Jeff's approval on " + ts(5, 15, 30)[:10] + ". "
            "Use $150M in your models.\n\n"
            "Andy"
        ),
        "thread_id": "thread_cpd_006",
        "folder": "fastow/sent",
    },
    # ── Thread 17: WFA – role conflict ──────────────────────────────────────
    {
        "subject": "WFA ownership transfer – Mark to Lavorato",
        "from": "jeff.skilling@enronenergy.com",
        "to": ["john.lavorato@enronenergy.com", "rebecca.mark@enronenergy.com"],
        "cc": ["sherron.watkins@enronenergy.com"],
        "date": ts(31, 8, 30),
        "body": (
            "John, Rebecca,\n\n"
            "Following Louise's promotion, I'm formalizing the WFA ownership transfer. "
            "John Lavorato is now project owner for WFA. Rebecca Mark moves to sponsor role.\n\n"
            "Jeff"
        ),
        "thread_id": "thread_wfa_006",
        "folder": "skilling/sent",
    },
]

def assign_ids(emails):
    for i, e in enumerate(emails):
        content_key = f"{e['from']}|{e['subject']}|{e['date']}"
        e["message_id"] = make_id(content_key)
        e["seq"] = i
    return emails

def save(emails, path):
    with open(path, "w") as f:
        for e in emails:
            f.write(json.dumps(e) + "\n")
    print(f"Wrote {len(emails)} emails to {path}")

if __name__ == "__main__":
    emails = assign_ids(EMAILS)
    save(emails, "corpus/sample_emails.jsonl")
    
    # Print summary
    senders = set(e["from"] for e in emails)
    projects = {"CPD", "WFA", "PEX"}
    print(f"Senders: {len(senders)}")
    print(f"Threads: {len(set(e['thread_id'] for e in emails))}")
    print(f"Projects covered: {projects}")
