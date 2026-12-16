import importlib.util
import io
import json
import contextlib
import time
import os
from pathlib import Path
import pty
import select
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('chat_display', Path(__file__).resolve().parents[1] / 'dsh-chat.py')
chat = importlib.util.module_from_spec(spec); spec.loader.exec_module(chat)

class DisplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.output = io.StringIO(); self.ui = chat.Activity(chat.Terminal(self.output, tty=False), self.tmp.name)
    def call(self, ident, name, args): self.ui.event({'type':'tool_call','callId':ident,'tool':name,'input':args})
    def result(self, ident, value='', status='completed', **kwargs): self.ui.event({'type':'tool_result','callId':ident,'status':status,'result':value, **kwargs})
    def test_final_response_once_and_no_reasoning(self):
        self.ui.event({'type':'thinking','text':'secret internal thoughts'})
        self.ui.event({'type':'text','text':'Hello'}); self.ui.event({'type':'text','text':'Hello world'})
        self.ui.event({'type':'final','text':'Hello world','reason':{'kind':'completed'}}); self.ui.finish()
        self.assertEqual(self.output.getvalue().count('Hello world'),1); self.assertNotIn('internal thoughts',self.output.getvalue())
    def test_plan_group_parallel_and_commentary(self):
        self.ui.event({'type':'text','text':'Inspecting files.'})
        plan=[{'content':'Inspect','status':'completed'},{'content':'Implement','status':'in_progress'}]
        self.call('p','todo_write',{'todos':plan}); self.result('p')
        self.call('a','ops_inspect_local_file',{'path':'a.py'}); self.call('b','ops_grep',{'pattern':'alignment'})
        self.result('b','found'); self.result('a','contents')
        self.call('c','bash',{'command':'pytest -q'}); self.result('c','19 passed')
        text=self.output.getvalue(); self.assertIn('Inspecting files.',text); self.assertIn('Plan · 1/2',text)
        self.assertIn('[>] Implement',text); self.assertIn('Searched for alignment',text); self.assertIn('Read a.py',text)
        self.assertIn('$ pytest -q',text); self.assertIn('19 passed',text)
    def test_shell_failure_and_sensitive_commands(self):
        self.call('a','bash',{'command':'API_KEY=topsecret pytest'}); self.result('a','bad\n[exit code: 2]')
        self.assertNotIn('topsecret',self.output.getvalue()); self.assertIn('command failed',self.output.getvalue()); self.assertEqual(self.ui.errors,1)
        self.call('b','bash',{'command':'sleep 50'}); self.result('b','[still running after 50ms; moved to background job 123]')
        self.assertIn('completion not observed',self.output.getvalue())
    def test_edit_observed_and_failure_visible(self):
        p=Path(self.tmp.name)/'a.txt'; p.write_text('old\n')
        self.call('e','edit',{'file_path':'a.txt'}); p.write_text('new\n'); self.result('e','done')
        self.call('f','write',{'file_path':'x'}); self.result('f','Permission denied',status='error')
        self.assertIn('(+1 -1)',self.output.getvalue()); self.assertIn('Permission denied',self.output.getvalue())
        self.assertEqual(self.ui.changed,{'a.txt'})
    def test_interruption_and_plain_status(self):
        self.call('c','bash',{'command':'sleep 10'}); self.ui.tick(); self.ui.finish(interrupted=True)
        self.assertIn('Unresolved calls: 1',self.output.getvalue()); self.assertIn('Slurm jobs may continue',self.output.getvalue())
        self.assertNotIn('\x1b',self.output.getvalue())
    def test_pty_status_cleanup_and_resize(self):
        master,slave=pty.openpty(); self.addCleanup(os.close,master); self.addCleanup(os.close,slave)
        with os.fdopen(os.dup(slave),'w') as stream:
            term=chat.Terminal(stream,tty=True)
            with mock.patch.object(chat.shutil,'get_terminal_size',return_value=os.terminal_size((12,24))): term.status('Working on a lengthy command')
            term.say('Finished'); term.close()
        data=''; deadline=time.monotonic()+2
        while 'Finished' not in data and time.monotonic()<deadline:
            ready,_,_=select.select([master],[],[],max(0,deadline-time.monotonic()))
            if ready: data+=os.read(master,4096).decode()
        self.assertIn('\x1b[2K',data); self.assertIn('Finished',data)
    def test_sanitized_native_stream_compact_and_verbose(self):
        fixture=Path(__file__).parent/'fixtures/headless-sanitized.jsonl'
        events=[json.loads(line) for line in fixture.read_text().splitlines()]
        for verbose in (False, True):
            output=io.StringIO(); ui=chat.Activity(chat.Terminal(output,tty=False),self.tmp.name,verbose)
            for event in events:
                ui.event(event)
                if event.get('type')=='final': break
            ui.finish()
            self.assertIn('shell-ok',output.getvalue()); self.assertIn('ops_status',ui.calls)
            self.assertEqual(output.getvalue().count('ops_status: ready, no issues.'),1)

    def test_subprocess_resume_and_overlay(self):
        root=Path(self.tmp.name); bindir=root/'bin'; bindir.mkdir(); log=root/'invocations'
        fake=bindir/'dsh'
        fake.write_text('#!'+os.sys.executable+'\n'+"""import json,sys
from pathlib import Path
a=sys.argv[1:]
with open("""+repr(str(log))+""",'a') as f:
 f.write(json.dumps({'args':a,'patch':Path(a[a.index('--patch')+1]).read_text()})+'\\n')
print(json.dumps({'type':'session','sessionId':'session-mock'}),flush=True)
print(json.dumps({'type':'text','text':'answer'}),flush=True)
print(json.dumps({'type':'final','sessionId':'session-mock','text':'answer','reason':{'kind':'completed'}}),flush=True)
""")
        fake.chmod(0o700); os_env=dict(os.environ,PATH=str(bindir)+os.pathsep+os.environ['PATH'])
        with mock.patch.dict(os.environ,os_env,clear=True), mock.patch.object(chat,'save'), contextlib.redirect_stdout(io.StringIO()):
            first,ok=chat.run_turn('hello',None,'flash','low',time.monotonic(),self.tmp.name,'workspace-write')
            second,ok2=chat.run_turn('again',first,'flash','low',time.monotonic(),self.tmp.name,'workspace-write')
        self.assertTrue(ok and ok2); self.assertEqual(first,second)
        rows=[json.loads(line) for line in log.read_text().splitlines()]; self.assertEqual(len(rows),2)
        self.assertNotIn('--session-id',rows[0]['args']); self.assertIn('--session-id',rows[1]['args'])
        self.assertEqual(rows[0]['patch'],rows[1]['patch'])
        for name in chat.DELEGATION_PLUGINS: self.assertIn('- id: '+name+'\n  disabled: true\n',rows[1]['patch'])

    def test_patch_and_slurm_submission(self):
        p=Path(self.tmp.name)/'patch.txt'; p.write_text('old\n')
        self.call('p','apply_patch',{'input':'*** Begin Patch\n*** Update File: patch.txt\n*** End Patch'})
        p.write_text('new\n'); self.result('p','ok')
        self.call('b','bash',{'command':'sbatch run.sbatch'}); self.result('b','Submitted batch job 123')
        self.assertIn('Applied patch: patch.txt',self.output.getvalue())
        self.assertIn('experiment completion not observed',self.output.getvalue())

    def test_keyboard_interrupt_cleans_up_process(self):
        class InterruptedStream:
            def __iter__(self): raise KeyboardInterrupt()
            def close(self): pass
        proc=mock.MagicMock(); proc.stdout=InterruptedStream(); proc.pid=1234; proc.poll.return_value=None
        output=io.StringIO()
        with mock.patch.object(chat.subprocess,'Popen',return_value=proc), \
             mock.patch.object(chat.os,'killpg') as kill, \
             contextlib.redirect_stdout(output):
            sid,ok=chat.run_turn('hello',None,'flash','low',time.monotonic(),self.tmp.name,'workspace-write')
        self.assertFalse(ok); kill.assert_called_once_with(1234,chat.signal.SIGINT)
        self.assertIn('Detached Slurm jobs may continue',output.getvalue())

    def test_timeout_plugin_jobs_and_truncation(self):
        self.call('b','bash',{'command':'run tests'}); self.result('b','partial\n[timed out after 100ms]')
        self.call('j','job_output',{'job_id':'j1'}); self.result('j','latest output\njob j1 [shell] running')
        self.call('c','compress',{}); self.result('c','plugin unavailable',status='error')
        self.call('d','bash',{'command':'echo test'}); self.result('d','partial',truncated=True)
        text=self.output.getvalue(); self.assertIn('timed out',text); self.assertIn('latest output',text)
        self.assertIn('plugin unavailable',text); self.assertIn('exit unknown',text)

    def test_commentary_deltas_and_no_plan(self):
        self.ui.event({'type':'text','text':'Inspect '}); self.ui.event({'type':'text','text':'files.'})
        self.call('x','ops_glob',{'pattern':['*.py']}); self.result('x','paths')
        self.ui.event({'type':'final','text':'Done.'}); self.ui.finish()
        self.assertIn('Inspect files.',self.output.getvalue()); self.assertNotIn('Plan ·',self.output.getvalue())
        self.assertIn('Done.',self.output.getvalue())

    def test_verbose_hides_reasoning_and_credentials(self):
        self.ui.verbose=True; self.ui.event({'type':'thinking','text':'private'}); self.call('a','ops_status',{}); self.result('a','token=secret')
        self.assertNotIn('private',self.output.getvalue()); self.assertNotIn('token=secret',self.output.getvalue())

if __name__ == '__main__': unittest.main()
