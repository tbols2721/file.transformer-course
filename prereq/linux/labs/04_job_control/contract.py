"""Literal expected fixed traces; strict receipt validation before native replay."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import termios
from native_support import strict_json, unpack_record, record_encoding, RESULT_CHUNK_SIZE

CASES=(
 'identity_and_handoff','interrupt_foreground_A','interrupt_foreground_B',
 'interrupt_byte_control','background_read_stop_resume','foreground_read_control',
 'background_write_allowed','background_write_stop_resume','handoff_rejection')
SIGNALS=[2,21,22,20,15,1,18]
EXPECTED_EVENTS={
 'identity_and_handoff':[('foreground','A1'),('foreground','B1')],
 'interrupt_foreground_A':[('foreground','A1'),('input','03'),('terminated','A1',2),('terminated','A2',2),('alive','B1')],
 'interrupt_foreground_B':[('foreground','B1'),('input','03'),('terminated','B1',2),('alive','A1'),('alive','A2')],
 'interrupt_byte_control':[('foreground','B1'),('input','03'),('read','B1','03')],
 'background_read_stop_resume':[('foreground','A1'),('stop','B1',21),('foreground','B1'),('continue','B1'),('input','58'),('read','B1','58')],
 'foreground_read_control':[('foreground','B1'),('input','58'),('read','B1','58')],
 'background_write_allowed':[('foreground','A1'),('output','57'),('write','B1','57')],
 'background_write_stop_resume':[('foreground','A1'),('stop','B1',22),('foreground','B1'),('continue','B1'),('output','57'),('write','B1','57')],
 'handoff_rejection':[('foreground','A1'),('local_refusal','X1'),('kernel_refusal',1),('non_tty_refusal',25)],
}
SOURCES=(
 'linux/labs/04_job_control/PRIMARY_SOURCES.md',
 'linux/lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md',
 'linux/labs/04_job_control/README.md',
 'linux/labs/04_job_control/PROTOCOL.md',
 'linux/labs/04_job_control/native_support.py',
 'linux/labs/04_job_control/worker_fixture.py',
 'linux/labs/04_job_control/session_fixture.py',
 'linux/labs/04_job_control/contract.py',
 'linux/labs/04_job_control/test_job_control.py',
 'linux/labs/04_job_control/test_receipt.py',
 'linux/tools/check_job_control.py',
 'textbook/systems/labs/linux-job-control.js',
 'textbook/systems/tests/test_linux_job_control.cjs',
)


def exact(a,b):
 return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False)


def obj(value,keys):
 if type(value)is not dict or set(value)!=set(keys):raise ValueError('object schema mismatch')
 return value


def integer(value,minimum=0):
 if type(value)is not int or value<minimum:raise ValueError('plain integer required')
 return value


def closed(value,final_pending=0):
 obj(value,('acquired_count','close_attempt_count','remaining_count')+ (('final_control_descriptors_pending',)if final_pending else ()))
 for key in ('acquired_count','close_attempt_count','remaining_count'):integer(value[key])
 if value['remaining_count']!=final_pending or value['acquired_count']!=value['close_attempt_count']+final_pending:raise ValueError('descriptor cleanup mismatch')
 if final_pending and type(value['final_control_descriptors_pending'])is not int:raise ValueError('plain pending count required')
 if final_pending and value['final_control_descriptors_pending']!=final_pending:raise ValueError('pending control mismatch')


def identity(value):
 obj(value,('pid','state','ppid','pgid','sid','tty_nr','tpgid','starttime'))
 for key in ('pid','ppid','pgid','sid','starttime'):integer(value[key],1)
 for key in ('tty_nr','tpgid'):
  if type(value[key])is not int:raise ValueError('identity numeric type mismatch')
 if value['state']not in ('R','S','D','Z','T','t','I'):raise ValueError('unsupported process state')


def attrs(value,case):
 obj(value,('iflag','oflag','cflag','lflag','ispeed','ospeed','cc'))
 for key in ('iflag','oflag','cflag','lflag','ispeed','ospeed'):integer(value[key])
 if type(value['cc'])is not list or len(value['cc'])!=termios.NCCS:raise ValueError('control character shape mismatch')
 for item in value['cc']:
  integer(item)
  if item>255:raise ValueError('control byte out of range')
 for name in ('IGNBRK','BRKINT','PARMRK','ISTRIP','INLCR','IGNCR','ICRNL','IXON','IXOFF','IXANY'):
  if value['iflag']&getattr(termios,name):raise ValueError('unexpected input transformation')
 if value['oflag']&termios.OPOST:raise ValueError('unexpected output processing')
 if value['cflag']&termios.CSIZE!=termios.CS8 or value['cflag']&termios.PARENB:raise ValueError('wrong character policy')
 for name in ('ECHO','ECHONL','ICANON','IEXTEN'):
  if value['lflag']&getattr(termios,name):raise ValueError('unexpected local flag')
 if not value['lflag']&termios.NOFLSH:raise ValueError('NOFLSH required')
 if bool(value['lflag']&termios.ISIG)!=(case!='interrupt_byte_control'):raise ValueError('ISIG mismatch')
 if bool(value['lflag']&termios.TOSTOP)!=(case=='background_write_stop_resume'):raise ValueError('TOSTOP mismatch')
 if (value['cc'][termios.VINTR],value['cc'][termios.VMIN],value['cc'][termios.VTIME])!=(3,1,0):raise ValueError('fixed control byte mismatch')


def normalized(event,pgids):
 kind=event.get('kind')
 if kind=='foreground':
  obj(event,('kind','role','pgid'));integer(event['pgid'],1)
  if event['pgid']!=pgids[event['role']]:raise ValueError('foreground group identity mismatch')
  return(kind,event['role'])
 if kind in ('input','output'):
  obj(event,('kind','bytes_hex'))
  if event['bytes_hex']not in('03','58','57'):raise ValueError('unexpected bytes')
  return(kind,event['bytes_hex'])
 if kind in('terminated','stop'):
  obj(event,('kind','role','code','signal'));integer(event['code'],1);integer(event['signal'],1)
  if event['code']!=(2 if kind=='terminated'else 5):raise ValueError('wrong wait event class')
  return(kind,event['role'],event['signal'])
 if kind in('read','write'):
  obj(event,('kind','role','bytes_hex'));return(kind,event['role'],event['bytes_hex'])
 if kind in('alive','continue','local_refusal'):
  obj(event,('kind','role'));return(kind,event['role'])
 if kind in('kernel_refusal','non_tty_refusal'):
  obj(event,('kind','errno'));integer(event['errno'],1);return(kind,event['errno'])
 raise ValueError('unknown event kind')


def validate_case(value,case):
 obj(value,('case','fault','supervisor','caller_failure','supervisor_result_complete','supervisor_returncode','supervisor_echild_after_collection','descriptor_cleanup','observed_control_bytes','supervisor_chunks','supervisor_encoding','supervisor_buffer_hex'))
 if value['case']!=case or value['fault']!=''or value['caller_failure']is not None or value['supervisor_result_complete']is not True or type(value['supervisor_returncode'])is not int or value['supervisor_returncode']!=0 or value['supervisor_echild_after_collection']is not True:raise ValueError('normal caller result mismatch')
 chunks_match(value)
 closed(value['descriptor_cleanup']);integer(value['observed_control_bytes'])
 if value['observed_control_bytes']>4096:raise ValueError('caller byte limit exceeded')
 sup=value['supervisor'];obj(sup,('case','fault','supervisor_pid','coordinator_result','coordinator_chunks','coordinator_encoding','coordinator_buffer_hex','coordinator_ready','coordinator_returncode','registrations','registration_attempts','refused_registration','released_roles','partial_events','failure','cleanup_errors','adoption','descriptor_cleanup','coordinator_eof','observed_control_bytes','signal_policy'))
 integer(sup['supervisor_pid'],1);integer(sup['observed_control_bytes'])
 policy(sup['signal_policy'],'supervisor')
 if sup['case']!=case or sup['fault']!=''or sup['failure']is not None or sup['cleanup_errors']!=[]or sup['coordinator_eof']is not True or type(sup['coordinator_returncode'])is not int or sup['coordinator_returncode']!=0 or sup['observed_control_bytes']>7168:raise ValueError('normal supervisor mismatch')
 if not exact(sup['adoption'],{'events':[],'final_echild':True}):raise ValueError('normal adopted-child mismatch')
 closed(sup['descriptor_cleanup'],2)
 c=sup['coordinator_result'];obj(c,('case','fault','coordinator','attributes','failure','cleanup_errors','workers','descriptor_cleanup','observed_bytes','ready_roles','event_count','signal_policy'))
 if c['case']!=case or c['fault']!=''or c['failure']is not None or c['cleanup_errors']!=[]:raise ValueError('coordinator mismatch')
 integer(c['observed_bytes']);integer(c['event_count'])
 if c['observed_bytes']>7168 or c['event_count']!=len(sup['partial_events']):raise ValueError('observation accounting mismatch')
 closed(c['descriptor_cleanup'],2);policy(c['signal_policy'],'coordinator');identity(c['coordinator']);coord=c['coordinator']
 if coord['ppid']!=sup['supervisor_pid']or coord['pgid']!=coord['pid']or coord['sid']!=coord['pid']or coord['tty_nr']==0 or coord['tpgid']!=coord['pid']:raise ValueError('coordinator session/tty relation mismatch')
 attrs(c['attributes'],case)
 coordinator_ready(sup,c,case)
 roles=['A1','A2','B1']if case in('identity_and_handoff','interrupt_foreground_A','interrupt_foreground_B')else['A1','X1']if case=='handoff_rejection'else['A1','B1']
 if c['ready_roles']!=roles or type(sup['registrations'])is not list or len(sup['registrations'])!=len(roles):raise ValueError('worker inventory mismatch')
 if not exact(sup['released_roles'],roles)or not exact(sup['registration_attempts'],roles)or sup['refused_registration']is not None:raise ValueError('normal registration/release trace mismatch')
 pids={};pgids={};tty=None
 for role,registration in zip(roles,sup['registrations']):
  obj(registration,('ready','identity'));r=registration['ready'];i=registration['identity'];identity(i)
  obj(r,('kind','role','pid','ppid','pgid','sid','tty','attributes','foreground','default_signals','blocked_declared_signals','ignored_signals'))
  if r['kind']!='ready'or r['role']!=role:raise ValueError('ready mode mismatch')
  for key in('pid','ppid','pgid','sid'):integer(r[key],1)
  pids[role]=r['pid'];expected_group=pids['A1']if role=='A2'else r['pid'];expected_sid=r['pid']if role=='X1'else coord['pid']
  if r['ppid']!=coord['pid']or r['pgid']!=expected_group or r['sid']!=expected_sid:raise ValueError('worker group/session relation mismatch')
  if any(i[key]!=r[key]for key in('pid','ppid','pgid','sid')):raise ValueError('registration raw identity mismatch')
  if role=='X1':
   if r['foreground']is not None or i['tty_nr']!=0 or i['tpgid']!=-1:raise ValueError('foreign child unexpectedly owns tty')
  elif type(r['foreground'])is not int or r['foreground']!=coord['pid']or i['tty_nr']!=coord['tty_nr']or i['tpgid']!=coord['pid']:raise ValueError('worker controlling tty mismatch')
  obj(r['tty'],('rdev','name'));integer(r['tty']['rdev'],1)
  if type(r['tty']['name'])is not str or not re.fullmatch(r'/dev/pts/[0-9]+',r['tty']['name']):raise ValueError('unexpected tty name')
  if tty is None:tty=r['tty']
  if not exact(r['tty'],tty)or not exact(r['attributes'],c['attributes'])or not exact(r['default_signals'],SIGNALS)or not exact(r['blocked_declared_signals'],[])or not exact(r['ignored_signals'],[]):raise ValueError('terminal/signal policy mismatch')
  pgids[role]=r['pgid']
 all_pids=list(pids.values())+[coord['pid'],sup['supervisor_pid']]
 if len(set(all_pids))!=len(all_pids):raise ValueError('duplicate dynamic process identity')
 trace=[normalized(event,pgids)for event in sup['partial_events']]
 if not exact(trace,EXPECTED_EVENTS[case]):raise ValueError('fixed ordered observation mismatch')
 if type(c['workers'])is not list or [w.get('role')for w in c['workers']]!=roles:raise ValueError('collected worker inventory mismatch')
 victims=['A1','A2']if case=='interrupt_foreground_A'else['B1']if case=='interrupt_foreground_B'else[]
 for w in c['workers']:
  obj(w,('role','pid','returncode','event','echild_after_collection'));integer(w['pid'],1)
  expected=-2 if w['role']in victims else 0
  if type(w['returncode'])is not int or w['returncode']!=expected or w['pid']!=pids[w['role']]or w['echild_after_collection']is not True:raise ValueError('actual terminal result mismatch')
  if not exact(w['event'],{'pid':w['pid'],'code':2 if expected else 1,'status':2 if expected else 0}):raise ValueError('wait result mismatch')
 return value


FAULT_NAMES=('after_pty','after_spawn','pin_caller','pin_supervisor','pin_coordinator',
 'malformed_ready','missing_ready','coordinator_error','coordinator_death',
 'ignore_term','action_timeout','lost_membership','close_after_release','spawn_interrupt','second_pipe_allocation','death_before_ack','registration_refusal','stopped_coordinator_death','pipe_interrupt','close_during_preboot_cleanup','abort_budget_exhausted','partial_result')



def chunks_match(value):
 if type(value['supervisor_buffer_hex'])is not str or value['supervisor_buffer_hex']!='':raise ValueError('accepted caller has undispatched control bytes')
 chunks=value['supervisor_chunks']
 if type(chunks)is not list or any(type(x)is not str or not x or len(x)>RESULT_CHUNK_SIZE for x in chunks)or sum(len(x)for x in chunks)>16384:raise ValueError('observed result chunks mismatch')
 if value['supervisor_result_complete']is True:
  if not chunks or any(len(x)!=RESULT_CHUNK_SIZE for x in chunks[:-1]):raise ValueError('supervisor full chunk width mismatch')
  if type(value['supervisor_encoding'])is not dict:raise ValueError('missing supervisor codec metadata')
  try:decoded=unpack_record(''.join(chunks),value['supervisor_encoding'])
  except (ValueError,TypeError)as error:raise ValueError('incomplete observed result serialization')from error
  if not exact(decoded,value['supervisor']):raise ValueError('raw chunk/decoded result mismatch')
 elif chunks or value['supervisor_encoding']is not None:raise ValueError('accepted pre-BOOT fault has result chunks')

def policy(value,role):
 expected={'default':[21,22,20,18],'ignored':[],'handled':[2,15,1],'blocked':[]} if role=='supervisor' else {'default':[2,21,22,20,15,18],'ignored':[1],'handled':[],'blocked':[]}
 if not exact(value,expected):raise ValueError('actual owner signal policy mismatch')


def failure(value,kind,number=None,message=None):
 obj(value,('type','errno','message','notes'))
 if type(value['type'])is not str or value['type']!=kind or not exact(value['errno'],number) or type(value['message'])is not str or type(value['notes'])is not list or value['notes']!=[]:raise ValueError('fault error identity mismatch')
 if message is not None and value['message']!=('[Errno '+str(number)+'] '+message if kind=='OSError' else message):raise ValueError('fault message mismatch')


def collected(value,expected_pid=None,allowed=(0,-1,-9,-15)):
 obj(value,('role','pid','returncode','event','echild_after_collection'))
 integer(value['pid'],1)
 if value['role']not in('A1','A2','B1','X1')or type(value['returncode'])is not int or value['returncode']not in allowed or value['echild_after_collection']is not True or expected_pid is not None and value['pid']!=expected_pid:raise ValueError('fault collected child mismatch')
 code=value['returncode']
 if not exact(value['event'],{'pid':value['pid'],'code':1 if code>=0 else 2,'status':code if code>=0 else -code}):raise ValueError('fault wait status mismatch')


def fault_registrations(sup,c,roles):
 if type(sup['registrations'])is not list or len(sup['registrations'])!=len(roles):raise ValueError('fault registration inventory mismatch')
 ids={};coord_id=None
 for role,entry in zip(roles,sup['registrations']):
  obj(entry,('ready','identity'));r=entry['ready'];i=entry['identity'];identity(i)
  obj(r,('kind','role','pid','ppid','pgid','sid','tty','attributes','foreground','default_signals','blocked_declared_signals','ignored_signals'))
  for key in('pid','ppid','pgid','sid'):integer(r[key],1)
  if r['role']!=role or r['kind']!='ready' or any(r[key]!=i[key]for key in('pid','ppid','pgid','sid')):raise ValueError('fault READY identity mismatch')
  if coord_id is None:coord_id=r['ppid']
  ids[role]=r['pid']
  if r['ppid']!=coord_id or r['sid']!=coord_id or r['pgid']!=(ids['A1']if role=='A2'else r['pid']) or type(r['foreground'])is not int or r['foreground']!=coord_id or i['tty_nr']==0 or i['tpgid']!=coord_id:raise ValueError('fault READY relation mismatch')
  obj(r['tty'],('rdev','name'));integer(r['tty']['rdev'],1)
  if type(r['tty']['name'])is not str or not re.fullmatch(r'/dev/pts/[0-9]+',r['tty']['name']):raise ValueError('fault tty mismatch')
  attrs(r['attributes'],sup['case'])
  if not exact(r['default_signals'],SIGNALS)or not exact(r['blocked_declared_signals'],[])or not exact(r['ignored_signals'],[]):raise ValueError('fault worker policy mismatch')
  if c is not None and (coord_id!=c['coordinator']['pid'] or not exact(r['attributes'],c['attributes'])or i['tty_nr']!=c['coordinator']['tty_nr']):raise ValueError('fault coordinator relation mismatch')
 if len(set(list(ids.values())+([coord_id]if coord_id else[])+[sup['supervisor_pid']]))!=len(ids)+(1 if coord_id else 0)+1:raise ValueError('duplicate fault process identity')
 return ids




def coordinator_ready(sup,c,case,absent=False):
 if type(sup['coordinator_buffer_hex'])is not str or sup['coordinator_buffer_hex']!='':raise ValueError('accepted supervisor has undispatched control bytes')
 chunks=sup['coordinator_chunks']
 if type(chunks)is not list or any(type(x)is not str or not x or len(x)>RESULT_CHUNK_SIZE for x in chunks)or sum(len(x)for x in chunks)>16384:raise ValueError('coordinator raw chunk shape mismatch')
 if sup['coordinator_result']is not None:
  if any(len(x)!=RESULT_CHUNK_SIZE for x in chunks[:-1]):raise ValueError('coordinator full chunk width mismatch')
  if not chunks or not exact(unpack_record(''.join(chunks),sup['coordinator_encoding']),sup['coordinator_result']):raise ValueError('coordinator raw/decoded reconciliation mismatch')
  if not exact(sup['coordinator_encoding'],record_encoding(sup['coordinator_result'])):raise ValueError('coordinator encoding metadata mismatch')
 elif sup['coordinator_encoding']is not None:raise ValueError('missing coordinator claims encoding')
 r=sup['coordinator_ready']
 if absent:
  if r is not None:raise ValueError('unreleased coordinator reported controlling tty')
  return
 obj(r,('kind','identity','tty','attributes','signal_policy'));identity(r['identity']);i=r['identity']
 if r['kind']!='coordinator_ready'or i['ppid']!=sup['supervisor_pid']or i['sid']!=i['pid']or i['pgid']!=i['pid']or i['tty_nr']==0 or i['tpgid']!=i['pid']:raise ValueError('retained coordinator readiness mismatch')
 policy(r['signal_policy'],'coordinator');attrs(r['attributes'],case)
 obj(r['tty'],('rdev','name'));integer(r['tty']['rdev'],1)
 if type(r['tty']['name'])is not str or not re.fullmatch(r'/dev/pts/[0-9]+',r['tty']['name']):raise ValueError('coordinator tty name mismatch')
 if c is not None and(not exact(r['identity'],c['coordinator'])or not exact(r['attributes'],c['attributes'])or not exact(r['signal_policy'],c['signal_policy'])):raise ValueError('coordinator readiness/final metadata mismatch')


def boundary_fault(r,name):
 obj(r,('case','fault','supervisor','caller_failure','supervisor_result_complete','supervisor_returncode','supervisor_echild_after_collection','descriptor_cleanup','observed_control_bytes','supervisor_chunks','supervisor_encoding','supervisor_buffer_hex'))
 if r['case']!='identity_and_handoff'or r['fault']!=('pin_caller'if name=='close_during_preboot_cleanup'else'')or r['supervisor']is not None or r['supervisor_result_complete']is not False or type(r['supervisor_returncode'])is not int or r['supervisor_returncode']!=0 or r['supervisor_echild_after_collection']is not True:raise ValueError('boundary cleanup failed to collect owned supervisor')
 chunks_match(r);closed(r['descriptor_cleanup']);integer(r['observed_control_bytes'])
 if r['observed_control_bytes']>4096:raise ValueError('boundary caller observation budget exceeded')
 e=r['caller_failure'];obj(e,('type','errno','message','notes'))
 expected=['OSError',5,'[Errno 5] fixed post-spawn pidfd acquisition failure']if name=='close_during_preboot_cleanup'else['ValueError',None,'fixed budget fault before supervisor BOOT']
 if not exact([e['type'],e['errno'],e['message']],expected)or type(e['notes'])is not list or len(e['notes'])!=1 or type(e['notes'][0])is not str or not e['notes'][0].startswith('caller cleanup failure: 'if name=='close_during_preboot_cleanup'else'caller cooperative cleanup failure: '):raise ValueError('boundary original/secondary error mismatch')
 phrase='writer close result after release'if name=='close_during_preboot_cleanup'else'observer total byte limit exceeded'
 if phrase not in e['notes'][0]or name=='abort_budget_exhausted'and r['observed_control_bytes']!=0:raise ValueError('boundary retained secondary error mismatch')
 return r

def extra_fault(result,name):
 obj(result,('case','fault','supervisor','caller_failure','supervisor_result_complete','supervisor_returncode','supervisor_echild_after_collection','descriptor_cleanup','observed_control_bytes','supervisor_chunks','supervisor_encoding','supervisor_buffer_hex'))
 case='background_read_stop_resume'if name=='stopped_coordinator_death'else'identity_and_handoff'
 if result['case']!=case or result['fault']!=name or result['caller_failure']is not None or result['supervisor_result_complete']is not True or type(result['supervisor_returncode'])is not int or result['supervisor_returncode']!=0 or result['supervisor_echild_after_collection']is not True:raise ValueError('extra fault caller mismatch')
 chunks_match(result);closed(result['descriptor_cleanup']);integer(result['observed_control_bytes'])
 if result['observed_control_bytes']>4096:raise ValueError('caller directed-edge bound exceeded')
 sup=result['supervisor'];obj(sup,('case','fault','supervisor_pid','coordinator_result','coordinator_chunks','coordinator_encoding','coordinator_buffer_hex','coordinator_ready','coordinator_returncode','registrations','registration_attempts','refused_registration','released_roles','partial_events','failure','cleanup_errors','adoption','descriptor_cleanup','coordinator_eof','observed_control_bytes','signal_policy'))
 integer(sup['supervisor_pid'],1);integer(sup['observed_control_bytes']);policy(sup['signal_policy'],'supervisor');closed(sup['descriptor_cleanup'],2)
 if sup['observed_control_bytes']>7168:raise ValueError('extra fault supervisor observation budget exceeded')
 code=0 if name in('registration_refusal','partial_result')else 24 if name=='death_before_ack'else 25
 if sup['case']!=case or sup['fault']!=name or type(sup['coordinator_returncode'])is not int or sup['coordinator_returncode']!=code or sup['cleanup_errors']!=[]or sup['coordinator_eof']is not True:raise ValueError('extra fault coordinator completion mismatch')
 c=sup['coordinator_result']
 if name=='registration_refusal':
  obj(c,('case','fault','coordinator','attributes','failure','cleanup_errors','workers','descriptor_cleanup','observed_bytes','ready_roles','event_count','signal_policy'))
  identity(c['coordinator']);attrs(c['attributes'],case);policy(c['signal_policy'],'coordinator');closed(c['descriptor_cleanup'],2);integer(c['observed_bytes']);integer(c['event_count'])
  if c['case']!=case or c['fault']!=name or c['cleanup_errors']!=[]or c['observed_bytes']>7168 or c['ready_roles']!=['A1']or c['event_count']!=0 or c['coordinator']['ppid']!=sup['supervisor_pid']:raise ValueError('pin refusal coordinator cleanup mismatch')
  failure(c['failure'],'RuntimeError',None,'supervisor registration refused before RUN')
 elif c is not None:raise ValueError('partial/dead coordinator manufactured full result')
 coordinator_ready(sup,c,case)
 roles=['A1','B1']if name=='stopped_coordinator_death'else['A1','A2','B1']if name=='partial_result'else['A1']
 released=roles if name in('stopped_coordinator_death','partial_result')else[]
 if not exact(sup['registration_attempts'],roles)or not exact(sup['released_roles'],released):raise ValueError('RUN crossed registration fault gate')
 if name=='registration_refusal':
  if sup['registrations']!=[]:raise ValueError('refused worker registered')
  failure(sup['failure'],'OSError',5,'fixed supervisor worker registration refusal')
  temp=dict(sup);temp['registrations']=[sup['refused_registration']]
  ids=fault_registrations(temp,c,roles)
  if type(c['workers'])is not list or len(c['workers'])!=1:raise ValueError('pin refusal worker collection missing')
  if c['workers'][0].get('role')!='A1':raise ValueError('pin refusal collected role mismatch')
  collected(c['workers'][0],ids['A1'],(0,))
 else:
  if sup['refused_registration']is not None:raise ValueError('unexpected refused registration')
  failure(sup['failure'],'RuntimeError',None,'coordinator failed before complete evidence')
  ids=fault_registrations(sup,None,roles)
 expected=[{'kind':'foreground','role':'A1','pgid':ids['A1']},{'kind':'stop','role':'B1','code':5,'signal':21}]if name=='stopped_coordinator_death'else[{'kind':'foreground','role':'A1','pgid':ids['A1']},{'kind':'foreground','role':'B1','pgid':ids['B1']}]if name=='partial_result'else[]
 if not exact(sup['partial_events'],expected):raise ValueError('extra fault phase observation mismatch')
 if name=='partial_result'and(len(sup['coordinator_chunks'])!=1 or len(sup['coordinator_chunks'][0])!=256 or sup['coordinator_encoding']is not None):raise ValueError('partial inner serialization missing')
 if name in('death_before_ack','stopped_coordinator_death')and sup['coordinator_chunks']!=[]:raise ValueError('dead coordinator reported serialization')
 adoption=sup['adoption'];obj(adoption,('events','final_echild'))
 if adoption['final_echild']is not True or type(adoption['events'])is not list:raise ValueError('extra fault final ECHILD missing')
 if name in('registration_refusal','partial_result'):
  if adoption['events']!=[]:raise ValueError('normally collected worker became adopted')
 else:
  if len(adoption['events'])!=len(roles)or{e.get('pid')for e in adoption['events']}!=set(ids.values()):raise ValueError('extra fault adopted inventory mismatch')
  for event in adoption['events']:
   obj(event,('pid','code','status','returncode'));integer(event['pid'],1)
   rc=event['returncode']
   if type(rc)is not int or rc not in(0,-1,-9,-15)or not exact([event['code'],event['status']],[1 if rc>=0 else 2,rc if rc>=0 else-rc]):raise ValueError('extra fault adopted result mismatch')
 return result

def validate_faults(value):
 obj(value,FAULT_NAMES)
 for name in FAULT_NAMES:
  result=value[name]
  if name in('close_during_preboot_cleanup','abort_budget_exhausted'):
   boundary_fault(result,name);continue
  if name in('death_before_ack','registration_refusal','stopped_coordinator_death','partial_result'):
   extra_fault(result,name);continue
  if name in('second_pipe_allocation','pipe_interrupt'):
   obj(result,('result','calls','acquired','closed_errnos')if name=='second_pipe_allocation'else('result','acquired','closed_errnos'))
   if not exact(result['closed_errnos'],[9,9])or name=='second_pipe_allocation'and not exact(result['calls'],2)or type(result['acquired'])is not list or len(result['acquired'])!=2:raise ValueError('allocation fault oracle mismatch')
   for fd in result['acquired']:integer(fd,3)
   if len(set(result['acquired']))!=2:raise ValueError('duplicate allocation descriptor')
   r=result['result'];obj(r,('case','fault','supervisor','caller_failure','supervisor_result_complete','supervisor_returncode','supervisor_echild_after_collection','descriptor_cleanup','observed_control_bytes','supervisor_chunks','supervisor_encoding','supervisor_buffer_hex'))
   chunks_match(r)
   if r['case']!='identity_and_handoff'or r['fault']!=''or r['supervisor']is not None or r['supervisor_result_complete']is not False or r['supervisor_returncode']is not None or r['supervisor_echild_after_collection']is not False or not exact(r['descriptor_cleanup'],{'acquired_count':2,'close_attempt_count':2,'remaining_count':0}):raise ValueError('allocation failure created a child or leaked references')
   if r['supervisor_encoding']is not None:raise ValueError('pre-spawn codec metadata')
   if r['supervisor_chunks']!=[]:raise ValueError('pre-spawn result traffic')
   if type(r['observed_control_bytes'])is not int or r['observed_control_bytes']!=0:raise ValueError('pre-spawn observed traffic')
   failure(r['caller_failure'],'OSError'if name=='second_pipe_allocation'else'KeyboardInterrupt',24 if name=='second_pipe_allocation'else None,'fixed second pipe allocation failure'if name=='second_pipe_allocation'else'')
   continue
  if name=='close_after_release':
   obj(result,('calls','errno','remaining','closed_errnos'))
   if type(result['calls'])is not list or len(result['calls'])!=2:raise ValueError('close fault inventory mismatch')
   for fd in result['calls']:integer(fd,3)
   if len(set(result['calls']))!=2 or not exact([result['errno'],result['remaining'],result['closed_errnos']],[5,0,[9,9]]):raise ValueError('close fault oracle mismatch')
   continue
  obj(result,('case','fault','supervisor','caller_failure','supervisor_result_complete','supervisor_returncode','supervisor_echild_after_collection','descriptor_cleanup','observed_control_bytes','supervisor_chunks','supervisor_encoding','supervisor_buffer_hex'))
  case='foreground_read_control'if name=='action_timeout'else'identity_and_handoff'
  if result['case']!=case or result['fault']!=(''if name=='spawn_interrupt'else name)or type(result['supervisor_returncode'])is not int or result['supervisor_returncode']!=0 or result['supervisor_echild_after_collection']is not True:raise ValueError('fault caller identity/collection mismatch')
  chunks_match(result)
  closed(result['descriptor_cleanup']);integer(result['observed_control_bytes'])
  if result['observed_control_bytes']>4096:raise ValueError('fault caller byte limit exceeded')
  if name in('pin_caller','spawn_interrupt'):
   if result['supervisor']is not None or result['supervisor_result_complete']is not False:raise ValueError('pre-BOOT supervisor released')
   failure(result['caller_failure'],'KeyboardInterrupt'if name=='spawn_interrupt'else'OSError',None if name=='spawn_interrupt'else 5,''if name=='spawn_interrupt'else'fixed post-spawn pidfd acquisition failure')
   continue
  if result['caller_failure']is not None or result['supervisor_result_complete']is not True:raise ValueError('fault caller failed outside intended scope')
  sup=result['supervisor'];obj(sup,('case','fault','supervisor_pid','coordinator_result','coordinator_chunks','coordinator_encoding','coordinator_buffer_hex','coordinator_ready','coordinator_returncode','registrations','registration_attempts','refused_registration','released_roles','partial_events','failure','cleanup_errors','adoption','descriptor_cleanup','coordinator_eof','observed_control_bytes','signal_policy'))
  integer(sup['supervisor_pid'],1);integer(sup['observed_control_bytes']);closed(sup['descriptor_cleanup'],2);policy(sup['signal_policy'],'supervisor')
  if sup['case']!=case or sup['fault']!=name or sup['cleanup_errors']!=[]or sup['observed_control_bytes']>7168 or type(sup['coordinator_returncode'])is not int or sup['coordinator_returncode']!=(23 if name=='coordinator_death'else 0):raise ValueError('fault supervisor mismatch')
  if sup['coordinator_eof']is not (name!='pin_supervisor'):raise ValueError('fault coordinator EOF mismatch')
  c=sup['coordinator_result']
  if name=='pin_supervisor':
   if c is not None or sup['registrations']!=[]or sup['partial_events']!=[]:raise ValueError('pre-BOOT coordinator released')
   failure(sup['failure'],'OSError',5,'fixed post-spawn pidfd acquisition failure')
  elif name=='coordinator_death':
   if c is not None or sup['partial_events']!=[]:raise ValueError('dead coordinator manufactured full evidence')
   failure(sup['failure'],'RuntimeError',None,'coordinator failed before complete evidence')
  else:
   if sup['failure']is not None:raise ValueError('unexpected supervisor failure')
   obj(c,('case','fault','coordinator','attributes','failure','cleanup_errors','workers','descriptor_cleanup','observed_bytes','ready_roles','event_count','signal_policy'))
   integer(c['observed_bytes']);integer(c['event_count']);closed(c['descriptor_cleanup'],2);policy(c['signal_policy'],'coordinator')
   if c['case']!=case or c['fault']!=name or c['cleanup_errors']!=[]or c['observed_bytes']>7168 or c['event_count']!=len(sup['partial_events']):raise ValueError('fault coordinator accounting mismatch')
   kind='ValueError'if name=='malformed_ready'else'TimeoutError'if name in('missing_ready','action_timeout')else'RuntimeError'if name=='lost_membership'else'OSError'
   message={'after_pty':'fixed failure after PTY acquisition','after_spawn':'fixed failure after successful worker spawn','pin_coordinator':'fixed post-spawn pidfd acquisition failure','malformed_ready':'worker READY identity mismatch','missing_ready':'fixed fixture phase threshold exceeded','action_timeout':'fixed fixture phase threshold exceeded','lost_membership':'refusing lost/foreign group ownership','coordinator_error':'fixed coordinator ordinary error','ignore_term':'fixed failure after TERM policy action'}[name]
   failure(c['failure'],kind,5 if kind=='OSError'else None,message)
   if name=='after_pty':
    if c['coordinator']is not None or c['attributes']is not None:raise ValueError('post-PTY fault claims controlling tty')
   else:
    identity(c['coordinator']);coord=c['coordinator']
    if coord['ppid']!=sup['supervisor_pid']or coord['sid']!=coord['pid']or coord['pgid']!=coord['pid']or coord['tty_nr']==0 or coord['tpgid']!=coord['pid']:raise ValueError('fault coordinator identity mismatch')
    attrs(c['attributes'],case)
  coordinator_ready(sup,c,case,absent=name in('after_pty','pin_supervisor'))
  roles=[]if name in('after_pty','after_spawn','pin_supervisor','pin_coordinator')else['A1','A2']if name in('malformed_ready','missing_ready')else['A1','B1']if name=='action_timeout'else['A1','A2','B1']
  if not exact(sup['registration_attempts'],roles)or not exact(sup['released_roles'],roles)or sup['refused_registration']is not None:raise ValueError('fault registration/release sequence mismatch')
  ids=fault_registrations(sup,c,roles)
  if c is not None:
   if c['ready_roles']!=roles:raise ValueError('fault READY inventory mismatch')
   workers=[]if name=='after_pty'else['A1']if name in('after_spawn','pin_coordinator')else['A1','B1']if name=='action_timeout'else['A1','A2','B1']
   if type(c['workers'])is not list or [w.get('role')for w in c['workers']]!=workers:raise ValueError('fault collected inventory mismatch')
   for w in c['workers']:
    allowed=(-9,)if name=='ignore_term'and w['role']=='B1'else(0,)if name in('after_spawn','pin_coordinator')or name in('malformed_ready','missing_ready')and w['role']=='B1'else(0,-1,-9,-15)
    collected(w,ids.get(w['role']),allowed)
   if len({w['pid']for w in c['workers']})!=len(workers):raise ValueError('duplicate fault collected child')
  events=[{'kind':'term_ignored','role':'B1','signal_policy':{'default':[2,21,22,20,1,18],'ignored':[15],'handled':[],'blocked':[]}}]if name=='ignore_term'else[{'kind':'foreground','role':'B1','pgid':ids['B1']}]if name=='action_timeout'else[]
  if not exact(sup['partial_events'],events):raise ValueError('fault event sequence mismatch')
  adoption=sup['adoption'];obj(adoption,('events','final_echild'))
  if adoption['final_echild']is not True or type(adoption['events'])is not list:raise ValueError('fault adoption completion mismatch')
  if name!='coordinator_death':
   if adoption['events']!=[]:raise ValueError('unexpected adopted child')
  else:
   if len(adoption['events'])!=3 or {e.get('pid')for e in adoption['events']}!=set(ids.values()):raise ValueError('adoption inventory mismatch')
   for e in adoption['events']:
    obj(e,('pid','code','status','returncode'));integer(e['pid'],1)
    if type(e['returncode'])is not int or e['returncode']not in(0,-1,-9,-15)or not exact([e['code'],e['status']],[1 if e['returncode']>=0 else 2,e['returncode']if e['returncode']>=0 else-e['returncode']]):raise ValueError('adoption actual result mismatch')
 return value


def source_hashes(base):
 return {name:hashlib.sha256((Path(base)/name).read_bytes()).hexdigest()for name in SOURCES}


def validate_receipt(value,base,test_names):
 obj(value,('schema','scope','status','started_at','finished_at','runtime','sources','tests','observations','fault_observations','transcript','failure','ok'))
 if value['schema']!='linux016-native-v1'or value['scope']!='fixed owned Linux016 mechanisms; no shell job implementation'or value['status']!='complete'or value['ok']is not True or value['failure']is not None:raise ValueError('receipt status mismatch')
 if not exact(value['sources'],source_hashes(base)):raise ValueError('source identity mismatch before native replay')
 tests=value['tests'];obj(tests,('names','count','failures','errors','skipped'))
 if not exact(tests,{'names':list(test_names),'count':len(test_names),'failures':[],'errors':[],'skipped':[]}):raise ValueError('exact test inventory mismatch')
 if type(value['transcript']) is not str:raise ValueError('test transcript required')
 validate_faults(value['fault_observations'])
 obj(value['observations'],CASES)
 for case in CASES:validate_case(value['observations'][case],case)
 runtime=value['runtime'];obj(runtime,('host','surface','kernel','machine','python','sys_platform'))
 if any(type(v)is not str or not v for v in runtime.values())or runtime['surface']!='Linux CLI owned fixture execution'or runtime['sys_platform']!='linux':raise ValueError('runtime shape mismatch')
 for key in('started_at','finished_at'):
  if type(value[key])is not str or not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+\+00:00',value[key]):raise ValueError('timestamp shape mismatch')
