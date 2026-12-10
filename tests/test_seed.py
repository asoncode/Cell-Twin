import unittest
from celltwin.metrology import Decision, Measurement, inspect
from celltwin.controls import Controller

class SeedTests(unittest.TestCase):
    def test_measurements(self):
        self.assertEqual(inspect(Measurement(46,80,.02)),Decision.PASS)
        self.assertEqual(inspect(Measurement(46.5,80,.02)),Decision.FAIL)
        self.assertEqual(inspect(Measurement(46.14,80,.03)),Decision.INCONCLUSIVE)
        self.assertEqual(inspect(Measurement(46,80,.02,.1)),Decision.INCONCLUSIVE)
        self.assertEqual(inspect(Measurement(float('nan'),80,.02)),Decision.INCONCLUSIVE)
    def test_controller(self):
        c=Controller(); c.trigger('a', 10); c.trigger('b', 10); c.trigger('c', 10)
        self.assertEqual(c.result('a',Decision.PASS,9),'continue')
        self.assertEqual(c.result('b',Decision.FAIL,9),'reject')
        self.assertEqual(c.expire(11),['c'])
        self.assertEqual(c.completed['c'],'hold')
        with self.assertRaises(ValueError): c.trigger('c',20)

if __name__=='__main__': unittest.main()
