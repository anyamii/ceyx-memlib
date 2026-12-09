"""Offline raw evidence spans. Rules are intentionally conservative and auditable."""
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import re
from collections import Counter
from .index import split_spans, rrf

TZ = ZoneInfo('Asia/Tokyo')
VERSION = 'raw-rules-v1'

# Synthetic fixtures. Supply your own policy vocabulary when deploying.
PRIVATE_CUE = re.compile(r'fictional-private-cue|fictional-body-cue', re.I)

_WORK_PRIVATE_CUE = re.compile(
    r'\bfictional-private-cue-(?:filter|policy|label|lexicon)\b', re.I
)


def has_private_cue(text):
    return bool(PRIVATE_CUE.search(_WORK_PRIVATE_CUE.sub(' ', text)))


def labels(text):
    if re.search(r'从前.{0,12}(?:有|一只)|睡前故事|讲.{0,4}故事|角色扮演|童话', text):
        reality, reason = 'story', 'explicit_story_cue'
    elif re.search(r'fictional-social-cue', text):
        reality, reason = 'chat_interaction', 'explicit_chat_action'
    elif re.search(r'fictional-activity-cue|代码', text, re.I):
        reality, reason = 'real', 'explicit_external_activity'
    else:
        reality, reason = 'unknown', 'insufficient_domain_evidence'
    if has_private_cue(text):
        intimacy, ir = 'intimate', 'explicit_intimacy_cue'
    elif reality == 'real':
        intimacy, ir = 'ordinary', 'external_activity_without_intimacy_cue'
    else:
        intimacy, ir = 'unknown', 'insufficient_context'
    return dict(reality_mode=reality, intimacy=intimacy, label_reasons=[reason, ir], label_version=VERSION)

def group_messages(rows, minutes=15, limit=800, cutoffs=()):
    """Fixed elapsed window, day, size and query boundaries; never drop the tail.

    Long messages retain exact code-point offsets; no invented roles or timestamps.
    Query boundaries depend only on timestamps, never on gold or retrieval ranks.
    """
    cuts = sorted(datetime.fromisoformat(x) for x in cutoffs)
    units=[]
    for row in sorted(rows, key=lambda r:(datetime.fromisoformat(r['ts']), str(r['id']))):
        for a,b in split_spans(row['text'], limit=limit):
            units.append(dict(message_id=row['id'], role=row.get('role','user'), timestamp=row['ts'],
                              start=a, end=b, text=row['text'][a:b]))
    groups=[]; current=[]; size=0
    def finish():
        if not current:return
        text='\n'.join(u['text'] for u in current)
        key='|'.join(f"{u['message_id']}:{u['start']}:{u['end']}" for u in current)
        groups.append(dict(id='raw:'+hashlib.sha256(key.encode()).hexdigest()[:20], source='raw',
                           parent_id='raw:'+str(current[0]['message_id']), text=text,
                           date=datetime.fromisoformat(current[0]['timestamp']).astimezone(TZ).date().isoformat(),
                           first_at=current[0]['timestamp'], available_at=current[-1]['timestamp'],
                           messages=[dict(u) for u in current], revision='snapshot-sha256',
                           source_hash=hashlib.sha256(text.encode()).hexdigest(), **labels(text)))
    for u in units:
        now=datetime.fromisoformat(u['timestamp'])
        if current:
            first=datetime.fromisoformat(current[0]['timestamp']);last=datetime.fromisoformat(current[-1]['timestamp'])
            if (now-first).total_seconds()>minutes*60 or now.astimezone(TZ).date()!=first.astimezone(TZ).date() or size+1+len(u['text'])>limit or any(last<c<=now for c in cuts):
                finish();current=[];size=0
        current.append(u);size+=len(u['text'])+bool(size)
    finish()
    return groups

def eligible(span, query, track='A'):
    if span['source']!='raw' or track=='A':return span['date'] is not None and span['date']<query['date']
    return datetime.fromisoformat(span['available_at'])<datetime.fromisoformat(query['ts'])

def merge(lanes, mode='rrf', order=('diary','raw'), tie=None):
    def ranked(ls):
        scores=rrf(ls,k=10)
        return sorted(scores,key=lambda i:(-scores[i],tie[i] if tie is not None else i))
    if mode=='rrf':return ranked([lane for src in order for lane in lanes.get(src,[])])
    per=[ranked(lanes.get(src,[])) for src in order]
    if mode=='four':per=[lane for src in order for lane in lanes.get(src,[])]
    result=[];seen=set()
    for j in range(max(map(len,per),default=0)):
        for lane in per:
            if j<len(lane) and lane[j] not in seen:result.append(lane[j]);seen.add(lane[j])
    if mode=='reserved':
        heads=[lane[0] for lane in per if lane]
        return list(dict.fromkeys(heads+ranked([lane for src in order for lane in lanes.get(src,[])])))
    return result

def render_evidence(span):
    header=f"{span['date']}|{span['source']}|{span['id']}|{span.get('reality_mode','unknown')}|{span.get('intimacy','unknown')}\n"
    if span['source']=='raw' and 'messages' in span:
        return header+'\n'.join(f"{u['role']}|{u['timestamp']}|{u['message_id']}[{u['start']}:{u['end']}]\n{u['text']}" for u in span['messages'])
    return header+span['text']

def whole_pack(ranked, by, budget=1200):
    """Whole spans only, labels charged, max 5 and <=2 per parent."""
    out=[];used=0;parents=Counter()
    for ident in ranked:
        r=by[ident];cost=len(render_evidence(r))
        if parents[r['parent_id']]>=2 or used+cost>budget:continue
        out.append(ident);used+=cost;parents[r['parent_id']]+=1
        if len(out)==5:break
    return out

class SnapshotSource:
    """Fail closed on missing, revised or deleted snapshot; reference spans stay exact."""
    def __init__(self, path, expected_sha256):
        from pathlib import Path
        self.path=Path(path);self.expected=expected_sha256
    def resolve(self, span):
        import json
        data=self.path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=self.expected:raise ValueError('source_revision_mismatch')
        rows={r['id']:r for r in map(json.loads,data.decode().splitlines())}
        pieces=[]
        for u in span['messages']:
            r=rows[u['message_id']]
            if r['ts']!=u['timestamp'] or r.get('role','user')!=u['role']:raise ValueError('source_identity_mismatch')
            pieces.append(r['text'][u['start']:u['end']])
        text='\n'.join(pieces)
        if hashlib.sha256(text.encode()).hexdigest()!=span['source_hash']:raise ValueError('span_hash_mismatch')
        return text
