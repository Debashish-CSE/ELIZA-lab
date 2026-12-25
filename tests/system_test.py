"""python tests/system_test.py"""
import os,sys,tempfile; os.environ['AIRS_DATA']=tempfile.mkdtemp(); os.environ['ELIZA_TESTING']='1'; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
from unittest import mock
from backend import app as A
from backend import transformers_ml as T
with mock.patch.object(T,'device_info',return_value={"torch":"x","cuda":False}) as d:
    A._warm(); assert d.call_count==1                                           # the warm-up calls the slow import path once
with mock.patch.object(T,'device_info',side_effect=RuntimeError("boom")): A._warm()   # and a failing check never breaks start-up
with mock.patch.object(A.threading,'Timer') as tm:
    A._warm_later(); tm.assert_called_once(); assert tm.call_args[0][1] is A._warm and tm.return_value.daemon is True and tm.return_value.start.called
assert any(h.__name__=='_warm_later' for h in A.app.router.on_startup)
print("SYSTEM TEST PASSED")
