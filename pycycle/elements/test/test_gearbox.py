import unittest

from openmdao.api import Problem
from openmdao.utils.assert_utils import assert_near_equal, assert_check_partials

from pycycle.elements.gearbox import Gearbox


class GearboxTestCase(unittest.TestCase):

    def _run(self, design):
        prob = Problem()
        prob.model.add_subsystem('gearbox', Gearbox(design=design), promotes=['*'])
        prob.setup(check=False, force_alloc_complex=True)

        prob.set_val('N_in', 6772.0, units='rpm')
        prob.set_val('N_out', 2184.5, units='rpm')
        prob.set_val('eff', 0.98)
        prob.set_val('trq_base', 23711.1, units='ft*lbf')
        if not design:
            prob.set_val('gear_ratio', 2184.5 / 6772.0)

        prob.run_model()
        return prob

    def test_power_balance(self):
        for design in (True, False):
            with self.subTest(design=design):
                prob = self._run(design)

                trq_in = prob.get_val('trq_in', units='ft*lbf')
                trq_out = prob.get_val('trq_out', units='ft*lbf')

                # the output shaft receives eff times the power taken from the input shaft
                pwr_in = -trq_in * 6772.0
                pwr_out = trq_out * 2184.5
                assert_near_equal(pwr_out / pwr_in, 0.98, 1e-10)
                assert_near_equal(trq_in, -23711.1 * 2184.5 / (6772.0 * 0.98), 1e-10)
                assert_near_equal(trq_out, 23711.1, 1e-10)

                partial_data = prob.check_partials(out_stream=None, method='cs')
                assert_check_partials(partial_data, atol=1e-8, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
