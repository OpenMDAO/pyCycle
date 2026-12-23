""" Tests the duct component. """

import unittest
import os

import numpy as np

from openmdao.api import Problem, Group, IndepVarComp
from openmdao.utils.assert_utils import assert_near_equal, assert_check_partials

from pycycle.thermo.thermo import Thermo
from pycycle.thermo.cea import species_data
from pycycle.elements.combustor import Combustor
from pycycle.elements.flow_start import FlowStart
from pycycle.mp_cycle import Cycle


fpath = os.path.dirname(os.path.realpath(__file__))
ref_data = np.loadtxt(fpath + "/reg_data/combustorJP7.csv",
                      delimiter=",", skiprows=1)

header = ['Fl_I.W', 'Fl_I.Pt', 'Fl_I.Tt', 'Fl_I.ht', 'Fl_I.s', 'Fl_I.MN', 'FAR', 'eff', 'Fl_O.MN',
          'Fl_O.Pt', 'Fl_O.Tt', 'Fl_O.ht', 'Fl_O.s', 'Wfuel', 'Fl_O.Ps', 'Fl_O.Ts', 'Fl_O.hs',
          'Fl_O.rhos', 'Fl_O.gams']

h_map = dict(((v_name, i) for i, v_name in enumerate(header)))


class BurnerTestCase(unittest.TestCase):

    def test_case1(self):

        prob = Problem()
        model = prob.model = Cycle()
        model.options['thermo_method'] = 'CEA'
        model.options['thermo_data'] = species_data.janaf

        model.add_subsystem('ivc', IndepVarComp('in_composition', [3.23319235e-04, 1.10132233e-05, 
                                                     5.39157698e-02, 1.44860137e-02]))

        model.add_subsystem('flow_start', FlowStart())
        model.add_subsystem('combustor', Combustor())

        model.pyc_connect_flow('flow_start.Fl_O', 'combustor.Fl_I')
        
        # model.set_input_defaults('Fl_I:tot:P', 100.0, units='lbf/inch**2')
        # model.set_input_defaults('Fl_I:tot:h', 100.0, units='Btu/lbm')
        # model.set_input_defaults('Fl_I:stat:W', 100.0, units='lbm/s')
        model.set_input_defaults('combustor.Fl_I:FAR', 0.0)
        model.set_input_defaults('combustor.MN', 0.5)


        # needed because composition is sized by connection
        # model.connect('ivc.in_composition', ['Fl_I:tot:composition', 'Fl_I:stat:composition', ])


        prob.set_solver_print(level=2)
        prob.setup(check=False, force_alloc_complex=True)

        # 6 cases to check against
        for i, data in enumerate(ref_data):

            # input flowstation
            # prob['Fl_I:tot:P'] = data[h_map['Fl_I.Pt']]
            # prob['Fl_I:tot:h'] = data[h_map['Fl_I.ht']]
            # prob['Fl_I:stat:W'] = data[h_map['Fl_I.W']]
            # prob['Fl_I:FAR'] = data[h_map['FAR']]
            prob.set_val('flow_start.P', data[h_map['Fl_I.Pt']], units='psi')
            prob.set_val('flow_start.T', data[h_map['Fl_I.Tt']], units='degR')
            prob.set_val('flow_start.W', data[h_map['Fl_I.W']], units='lbm/s')
            prob['combustor.Fl_I:FAR'] = data[h_map['FAR']]
            prob['combustor.MN'] = data[h_map['Fl_O.MN']]

            prob.run_model()

            # prob.model.combustor.mix_fuel.list_inputs(print_arrays=True)
            # prob.model.combustor.mix_fuel.list_outputs(print_arrays=True)
            # print(prob['combustor.Fl_I:tot:composition'])
            # print(prob['combustor.Fl_I:tot:n'])
            print(prob['combustor.Fl_I:tot:h'])
            print(prob['combustor.Fl_I:tot:P'])
            # exit()

            # check outputs
            tol = 1.0e-2

            npss = data[h_map['Fl_O.Pt']]
            pyc = prob['combustor.Fl_O:tot:P']
            rel_err = abs(npss - pyc) / npss
            print('Pt out:', npss, pyc, rel_err)
            self.assertLessEqual(rel_err, tol)

            npss = data[h_map['Fl_O.Tt']]
            pyc = prob['combustor.Fl_O:tot:T']
            rel_err = abs(npss - pyc) / npss
            print('Tt out:', npss, pyc, rel_err)
            self.assertLessEqual(rel_err, tol)

            npss = data[h_map['Fl_O.ht']]
            pyc = prob['combustor.Fl_O:tot:h']
            rel_err = abs(npss - pyc) / npss
            print('ht out:', npss, pyc, rel_err)
            self.assertLessEqual(rel_err, tol)

            npss = data[h_map['Fl_O.Ps']]
            pyc = prob['combustor.Fl_O:stat:P']
            rel_err = abs(npss - pyc) / npss
            print('Ps out:', npss, pyc, rel_err)
            self.assertLessEqual(rel_err, tol)

            npss = data[h_map['Fl_O.Ts']]
            pyc = prob['combustor.Fl_O:stat:T']
            rel_err = abs(npss - pyc) / npss
            print('Ts out:', npss, pyc, rel_err)
            self.assertLessEqual(rel_err, tol)

            npss = data[h_map['Wfuel']]
            pyc = prob['combustor.Fl_I:stat:W'] * (prob['combustor.Fl_I:FAR'])
            rel_err = abs(npss - pyc) / npss
            print('Wfuel:', npss, pyc, rel_err)
            self.assertLessEqual(rel_err, tol)

            print('')

            partial_data = prob.check_partials(out_stream=None, method='cs', 
                                               includes=['combustor.*',], excludes=['*.base_thermo.*', '*.mix_fuel.*'])
            assert_check_partials(partial_data, atol=1e-8, rtol=1e-8)

    def test_combustor_eff_and_qdot_cea(self):
        """Combustion efficiency and wall heat loss reduce exit enthalpy and temperature in CEA."""
        prob = Problem()
        model = prob.model = Cycle()
        model.options['thermo_method'] = 'CEA'
        model.options['thermo_data'] = species_data.janaf

        model.add_subsystem('flow_start', FlowStart())
        model.add_subsystem('combustor', Combustor(fuel_type='Jet-A(g)'))
        model.pyc_connect_flow('flow_start.Fl_O', 'combustor.Fl_I')
        model.set_input_defaults('combustor.MN', 0.1)

        prob.set_solver_print(level=-1)
        prob.setup(check=False, force_alloc_complex=True)

        prob.set_val('flow_start.P', 50.0, units='psi')
        prob.set_val('flow_start.T', 800.0, units='degR')
        prob.set_val('flow_start.W', 1.0, units='lbm/s')
        prob.set_val('combustor.Fl_I:FAR', 0.02)

        # Baseline: eff=1.0, Q_dot=0.0
        prob.run_model()
        t_ideal = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]
        h_ideal = prob.get_val('combustor.Fl_O:tot:h', units='Btu/lbm')[0]
        w_out_ideal = prob.get_val('combustor.Fl_O:stat:W', units='lbm/s')[0]

        # Non-ideal: eff=0.85, Q_dot=-10 Btu/s
        prob.set_val('combustor.eff', 0.85)
        prob.set_val('combustor.Q_dot', -10.0, units='Btu/s')
        prob.run_model()

        t_real = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]
        h_real = prob.get_val('combustor.Fl_O:tot:h', units='Btu/lbm')[0]
        w_fuel = prob.get_val('combustor.Wfuel', units='lbm/s')[0]
        w_out = prob.get_val('combustor.Fl_O:stat:W', units='lbm/s')[0]
        lhv = prob.get_val('combustor.LHV', units='Btu/lbm')[0]

        expected_h = h_ideal + (-10.0 - 0.15 * w_fuel * lhv) / w_out
        assert_near_equal(h_real, expected_h, 1e-8)
        assert_near_equal(w_out, w_out_ideal, 1e-10)
        self.assertLess(t_real, t_ideal - 150.0)

        # Analytic partials check on combustor.e_loss
        partial_data = prob.check_partials(
            out_stream=None, method='cs', includes=['combustor.e_loss']
        )
        assert_check_partials(partial_data, atol=1e-8, rtol=1e-8)

        # Zero efficiency cancels heat release (unburned temperature near inlet Tt)
        prob.set_val('combustor.eff', 0.0)
        prob.set_val('combustor.Q_dot', 0.0, units='Btu/s')
        prob.run_model()
        t_unburned = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]
        self.assertLess(abs(t_unburned - 800.0), 25.0)

    def test_combustor_eff_tabular(self):
        """Combustion efficiency and heat loss work with TABULAR AIR_JETA_TAB_SPEC."""
        from pycycle.constants import AIR_JETA_TAB_SPEC

        prob = Problem()
        model = prob.model = Cycle()
        model.options['thermo_method'] = 'TABULAR'
        model.options['thermo_data'] = AIR_JETA_TAB_SPEC

        model.add_subsystem('flow_start', FlowStart())
        model.add_subsystem('combustor', Combustor(fuel_type='FAR'))
        model.pyc_connect_flow('flow_start.Fl_O', 'combustor.Fl_I')
        model.set_input_defaults('combustor.MN', 0.1)

        prob.set_solver_print(level=-1)
        prob.setup(check=False, force_alloc_complex=True)

        prob.set_val('flow_start.P', 50.0, units='psi')
        prob.set_val('flow_start.T', 800.0, units='degR')
        prob.set_val('flow_start.W', 0.66, units='lbm/s')
        prob.set_val('combustor.Fl_I:FAR', 0.025)

        prob.run_model()
        t_ideal = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]
        h_ideal = prob.get_val('combustor.Fl_O:tot:h', units='Btu/lbm')[0]

        prob.set_val('combustor.eff', 0.88)
        prob.set_val('combustor.Q_dot', -5.0, units='Btu/s')
        prob.run_model()

        t_real = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]
        h_real = prob.get_val('combustor.Fl_O:tot:h', units='Btu/lbm')[0]
        w_fuel = prob.get_val('combustor.Wfuel', units='lbm/s')[0]
        w_out = prob.get_val('combustor.Fl_O:stat:W', units='lbm/s')[0]
        lhv = prob.get_val('combustor.LHV', units='Btu/lbm')[0]

        expected_h = h_ideal + (-5.0 - 0.12 * w_fuel * lhv) / w_out
        assert_near_equal(h_real, expected_h, 1e-8)
        self.assertLess(t_real, t_ideal - 150.0)

        partial_data = prob.check_partials(
            out_stream=None, method='cs', includes=['combustor.e_loss']
        )
        assert_check_partials(partial_data, atol=1e-8, rtol=1e-8)

    def test_combustor_default_lhv_all_fuels(self):
        """Default LHV auto-scales for non-Jet-A fuels so eff=0 yields near-zero burn."""
        for fuel_type, far in [('Methane', 0.015), ('H2', 0.006)]:
            prob = Problem()
            model = prob.model = Cycle()
            model.options['thermo_method'] = 'CEA'
            model.options['thermo_data'] = species_data.janaf

            model.add_subsystem('flow_start', FlowStart())
            model.add_subsystem('combustor', Combustor(fuel_type=fuel_type))
            model.pyc_connect_flow('flow_start.Fl_O', 'combustor.Fl_I')
            model.set_input_defaults('combustor.MN', 0.1)

            prob.set_solver_print(level=-1)
            prob.setup(check=False)

            prob.set_val('flow_start.P', 50.0, units='psi')
            prob.set_val('flow_start.T', 800.0, units='degR')
            prob.set_val('flow_start.W', 1.0, units='lbm/s')
            prob.set_val('combustor.Fl_I:FAR', far)
            prob.set_val('combustor.eff', 0.0)
            prob.run_model()

            t_out = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]
            self.assertLess(abs(t_out - 800.0), 30.0, msg=f'Fuel {fuel_type} T_out={t_out}')

    def test_combustor_fuel_h_promoted(self):
        """Setting promoted combustor.fuel_h adjusts mixed enthalpy per Issue #46."""
        prob = Problem()
        model = prob.model = Cycle()
        model.options['thermo_method'] = 'CEA'
        model.options['thermo_data'] = species_data.janaf

        model.add_subsystem('flow_start', FlowStart())
        model.add_subsystem('combustor', Combustor(fuel_type='Jet-A(g)'))
        model.pyc_connect_flow('flow_start.Fl_O', 'combustor.Fl_I')
        model.set_input_defaults('combustor.MN', 0.1)

        prob.set_solver_print(level=-1)
        prob.setup(check=False)

        prob.set_val('flow_start.P', 50.0, units='psi')
        prob.set_val('flow_start.T', 800.0, units='degR')
        prob.set_val('flow_start.W', 1.0, units='lbm/s')
        prob.set_val('combustor.Fl_I:FAR', 0.02)

        prob.run_model()
        h0 = prob.get_val('combustor.Fl_O:tot:h', units='Btu/lbm')[0]
        t0 = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]

        prob.set_val('combustor.fuel_h', -750.0, units='Btu/lbm')
        prob.run_model()
        h1 = prob.get_val('combustor.Fl_O:tot:h', units='Btu/lbm')[0]
        t1 = prob.get_val('combustor.Fl_O:tot:T', units='degR')[0]
        w_fuel = prob.get_val('combustor.Wfuel', units='lbm/s')[0]
        w_out = prob.get_val('combustor.Fl_O:stat:W', units='lbm/s')[0]

        assert_near_equal(h1, h0 + (-750.0 * w_fuel) / w_out, 1e-8)
        self.assertLess(t1, t0 - 30.0)


if __name__ == "__main__":
    unittest.main()
