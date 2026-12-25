import unittest

import numpy as np 

import openmdao.api as om
from openmdao.utils.assert_utils import assert_near_equal

from pycycle.constants import (AIR_JETA_TAB_SPEC, CEA_AIR_COMPOSITION, CEA_AIR_FUEL_COMPOSITION,
                               TAB_AIR_FUEL_COMPOSITION)
from pycycle.thermo.cea.species_data import wet_air
from pycycle.thermo.tabular.tabular_thermo import SetTotalTP
from pycycle.thermo.thermo import Thermo, ThermoAdd

class TabThermoUnitTest(unittest.TestCase): 

    def test_tab_thermo(self): 

        p = om.Problem()

        p.model = SetTotalTP(spec=AIR_JETA_TAB_SPEC, composition=TAB_AIR_FUEL_COMPOSITION)

        p.setup()

        p['composition'] = 0.04
        p['P'] = 101325*3
        p['T'] = 1000

        p.run_model()

        TOL = 5e-4 
        assert_near_equal(p.get_val('h'), -940746.85004758, tolerance=TOL)
        assert_near_equal(p.get_val('S'),  7967.73852287, tolerance=TOL)
        assert_near_equal(p.get_val('gamma'),  1.3094714, tolerance=TOL)
        assert_near_equal(p.get_val('Cp'),  1214.3836316, tolerance=TOL)
        assert_near_equal(p.get_val('Cv'),  927.3899091, tolerance=TOL)
        assert_near_equal(p.get_val('rho'),  1.05951464, tolerance=TOL)
        assert_near_equal(p.get_val('R'),  286.9948147750743, tolerance=TOL)

    def test_matches_cea_between_points(self):

        p = om.Problem()
        p.model.add_subsystem('mix', ThermoAdd(
            method='CEA', mix_mode='reactant',
            thermo_kwargs={'spec': wet_air, 'inflow_composition': CEA_AIR_COMPOSITION,
                           'mix_composition': 'Jet-A(g)'}))
        p.model.add_subsystem('cea', Thermo(
            mode='total_TP', fl_name='flow', method='CEA',
            thermo_kwargs={'spec': wet_air, 'composition': CEA_AIR_FUEL_COMPOSITION}))
        p.model.connect('mix.composition_out', 'cea.composition')
        p.model.add_subsystem('tab', SetTotalTP(spec=AIR_JETA_TAB_SPEC,
                                                composition=TAB_AIR_FUEL_COMPOSITION))
        p.setup()
        p.set_solver_print(level=-1)
        p.set_val('mix.Fl_I:stat:W', 1.0, units='kg/s')

        # Cold air (with a trace of fuel, since the CEA mixture is singular without any), products
        # near FAR = 0, and a turbine inlet. None is a table point.
        for far, P, T in ((1e-6, 20e3, 250.0), (0.001, 1.1e6, 1500.0), (0.025, 2.1e6, 1800.0)):
            with self.subTest(FAR=far, P=P, T=T):
                p.set_val('mix.mix:ratio', far)
                p.set_val('tab.composition', far)
                for name in ('cea', 'tab'):
                    p.set_val(f'{name}.P', P, units='Pa')
                    p.set_val(f'{name}.T', T, units='degK')
                p.run_model()

                S_err = p.get_val('tab.S', units='J/kg/degK') - p.get_val('cea.flow:S', units='J/kg/degK')
                h_err = p.get_val('tab.h', units='J/kg') - p.get_val('cea.flow:h', units='J/kg')
                self.assertLess(abs(S_err.item()), 0.5)
                self.assertLess(abs(h_err.item()) / p.get_val('cea.flow:Cp', units='J/kg/degK').item(), 0.5)


if __name__ == "__main__":

    unittest.main()
