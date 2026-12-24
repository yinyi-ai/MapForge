"""Single-instance ownership, browser leases and job protection."""
from pathlib import Path
import tempfile
import threading
import unittest

from wmtsdl.lifecycle import Instance, Lifetime


class InstanceTest(unittest.TestCase):
    def test_concurrent_ownership_and_relaunch(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Instance(tmp), Instance(tmp)
            try:
                self.assertTrue(first.acquire())
                self.assertFalse(second.acquire(reopen=False))
                self.assertFalse(first.requested())
                self.assertFalse(second.acquire())
                self.assertTrue(first.requested())
                self.assertFalse(first.requested())
                first.close()
                self.assertTrue(second.acquire())
            finally:
                first.close()
                second.close()
            self.assertFalse((Path(tmp)/'open.request').exists())


class LifetimeTest(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.job = threading.Lock()
        self.life = Lifetime(clock=lambda: self.now)

    def done(self, now):
        self.now = now
        return self.life.finished(self.job)

    def test_two_tabs_refresh_and_close(self):
        self.life.page('one', False)
        self.life.page('two', False)
        self.life.page('one', True)
        self.assertFalse(self.done(20))
        self.life.page('two', True)
        self.assertFalse(self.done(34))
        self.life.page('reload', False)
        self.assertFalse(self.done(60))
        self.life.page('reload', True)
        self.assertTrue(self.done(75))
        self.assertFalse(self.life.begin())

    def test_crash_and_reopen(self):
        self.life.page('a', False)
        self.assertFalse(self.done(120))
        self.life.opening()
        self.assertFalse(self.done(181))
        self.assertTrue(self.done(300))

    def test_long_job_does_not_exit(self):
        self.life.page('tab', True)
        with self.job:
            self.assertFalse(self.done(600))
            self.assertFalse(self.life.quit(self.job))
        self.assertFalse(self.done(601))
        self.assertTrue(self.done(615))

    def test_inflight_and_explicit_quit(self):
        self.assertTrue(self.life.begin())
        self.assertFalse(self.done(200))
        self.assertTrue(self.life.begin())
        self.assertFalse(self.life.quit(self.job))
        self.life.end()
        self.assertTrue(self.life.quit(self.job))
        self.assertFalse(self.life.begin())
        self.life.end()
        self.assertTrue(self.done(201))

    def test_headless_cli_keeps_running(self):
        self.life = Lifetime(auto=False, clock=lambda: self.now)
        self.assertFalse(self.done(86400))
        self.assertTrue(self.life.quit(self.job))
        self.assertTrue(self.done(86401))
