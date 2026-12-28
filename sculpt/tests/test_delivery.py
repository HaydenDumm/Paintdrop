"""Pure Python checks for the reconstruction delivery limits and GLB counter."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'skills/game-ready-character/scripts'))
import delivery


class TestDelivery(unittest.TestCase):
    def test_thresholds(self):
        cfg=delivery.settings({})
        self.assertEqual(cfg,(100000,120000,150000))
        for n,expected in ((100000,'preferred'),(100001,'within target'),
                    (120000,'within target'),(120001,'within limit'),
                    (150000,'within limit'),(150001,'over limit')):
            self.assertEqual(delivery.status(n,*cfg),expected)
        self.assertEqual(delivery.settings({'budget':87000}),(87000,87000,87000))
        for options in [{'budget':150001},{'target':160000},{'target':0},{'preferred':-1}]:
            with self.assertRaises(ValueError):
                delivery.settings(options)

    def test_count_separate_trim_and_shared_names(self):
        primitive={'mode':4,'attributes':{'POSITION':0},'indices':1}
        m={'name':'body','primitives':[primitive,primitive]}
        trim={'name':'edge','primitives':[dict(attributes={'POSITION':0})]}
        j=json.dumps({'accessors':[{'count':12},{'count':300}],
                      'meshes':[m,trim,trim]}).encode()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.glb'
            p.write_bytes(struct.pack('<4sIII4s',b'glTF',2,20+len(j),len(j),b'JSON')+j)
            self.assertEqual(delivery.measure(p),{'body':200,'edge':8})
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                delivery.measure(p)


if __name__=='__main__':
    unittest.main()
