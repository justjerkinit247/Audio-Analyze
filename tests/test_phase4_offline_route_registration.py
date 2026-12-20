import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"comfy"))
from phase4.check_runtime import ensure_offline_routes

class OfflineRoutesTests(unittest.TestCase):
    def test_routes_available_before_custom_node_import(self):
        class StubServer:
            pass
        routes = object()
        instance = ensure_offline_routes(StubServer,lambda: routes)
        self.assertIs(StubServer.instance,instance)
        self.assertIs(instance.routes,routes)

    def test_existing_instance_retained(self):
        class StubServer:
            instance = object()
        existing = StubServer.instance
        self.assertIs(ensure_offline_routes(StubServer,lambda: self.fail("replaced server")),existing)

if __name__=="__main__":
    unittest.main()
