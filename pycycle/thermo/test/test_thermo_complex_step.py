import unittest

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal

from pycycle.thermo.thermo import Thermo
from pycycle.thermo.cea import species_data
from pycycle import constants


class ThermoComplexStepTestCase(unittest.TestCase):

    def _totals(self, approx_method=None):
        p = om.Problem()
        sub = p.model.add_subsystem('sub', om.Group(), promotes=['*'])
        sub.add_subsystem('thermo', Thermo(mode='total_TP', method='CEA',
                                           thermo_kwargs={'composition': constants.CEA_AIR_COMPOSITION,
                                                          'spec': species_data.janaf}),
                          promotes=['*'])
        if approx_method is not None:
            p.model.approx_totals(method=approx_method)

        p.setup(force_alloc_complex=True)
        p.set_solver_print(level=-1)
        p.set_val('T', 1500, units='degK')
        p.set_val('P', 1.034210, units='bar')
        p.run_model()

        return p.compute_totals(of=['gamma', 'h'], wrt=['T'])

    def test_cea_complex_step_totals(self):
        # Complex step runs ChemEq and PropsRHS linearize() with complex arrays.
        J_exact = self._totals()
        J_cs = self._totals('cs')

        assert_near_equal(J_cs['gamma', 'T'], J_exact['gamma', 'T'], 1e-6)
        assert_near_equal(J_cs['h', 'T'], J_exact['h', 'T'], 1e-6)


if __name__ == "__main__":
    unittest.main()
