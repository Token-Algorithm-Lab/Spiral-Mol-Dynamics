"""Read Nsight SQLite API ordering and kernel streams without guessing boundaries."""
import json
import sqlite3
import sys
from pathlib import Path

db=sqlite3.connect(f'file:{sys.argv[1]}?mode=ro',uri=True)
tables={r[0] for r in db.execute('SELECT name FROM sqlite_master')}
report={'apis':[],'kernel_streams':[],'copies':0}
for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
    if table in tables:
        for start,end,name in db.execute(f'SELECT a.start,a.end,s.value FROM {table} a JOIN StringIds s ON a.nameId=s.id ORDER BY a.start'):
            report['apis'].append({'start':start,'end':end,'name':name})
report['apis'].sort(key=lambda r:r['start'])
for stream,name,count in db.execute('SELECT k.streamId,s.value,count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id GROUP BY k.streamId,s.value'):
    report['kernel_streams'].append({'stream':stream,'name':name,'count':count})
if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables:
    report['copies']=db.execute('SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY').fetchone()[0]
start=next(r['start'] for r in report['apis'] if r['name'].startswith('cudaStreamWaitEvent'))
end=next(r['end'] for r in report['apis'] if r['name'].startswith('cudaEventRecord'))
inside=[r for r in report['apis'] if start<=r['start']<end]
assert not any(any(word in r['name'] for word in ('Synchronize','Memcpy','Malloc','Free')) for r in inside)
solver_streams={r['stream'] for r in report['kernel_streams'] if not r['name'].startswith('consume(')}
consumer_streams={r['stream'] for r in report['kernel_streams'] if r['name'].startswith('consume(')}
assert len(solver_streams)==1 and len(consumer_streams)==1 and solver_streams.isdisjoint(consumer_streams)
assert report['copies']==0
report['enqueue_gate']={'start_ns':start,'end_ns':end,'passed':True,
                        'scope':'one warmed frame, initial input wait through output event recording',
                        'outside_sync_calls':[r for r in report['apis'] if 'Synchronize' in r['name'] and r['start']>=end]}
if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
