""" Tests the turbine component. """

import os
import unittest

import numpy as np

from openmdao.api import Problem, Group
from openmdao.utils.assert_utils import assert_near_equal, assert_check_partials

from pycycle.mp_cycle import Cycle
from pycycle.thermo.cea.species_data import janaf
from pycycle.connect_flow import connect_flow
from pycycle.constants import P_STDeng, T_STDeng
from pycycle.elements.turbine import CorrectedInputsCalc, Turbine
from pycycle.elements.flow_start import FlowStart
from pycycle.maps.lpt2269 import LPT2269

fpath = os.path.dirname(os.path.realpath(__file__))
ref_data = np.loadtxt(fpath + "/reg_data/turbine.csv", delimiter=",", skiprows=1)

header = [
    'Fl_I.W',
    'Fl_I.Pt',
    'Fl_I.Tt',
    'Fl_I.ht',
    'Fl_I.s',
    'Fl_I.MN',
    'Fl_O.Pt',
    'Fl_O.Tt',
    'Fl_O.ht',
    'Fl_O.s',
    'Fl_O.MN',
    'PRdes',
    'EffDes',
    'Power',
    'Nmech',
    'Fl_O.Ps',
    'Fl_O.Ts',
    'Fl_O.hs',
    'Fl_O.rhos',
    'Fl_O.gams',
    'effPoly']
h_map = dict(((v_name, i) for i, v_name in enumerate(header)))


class TurbineTestCase(unittest.TestCase):

    def setUp(self):

        self.prob = Problem()
        self.prob.model = Cycle()
        self.prob.model.options['thermo_method'] = 'CEA'
        self.prob.model.options['thermo_data'] = janaf

        self.prob.model.add_subsystem('flow_start', FlowStart())
        self.prob.model.add_subsystem('turbine', Turbine(map_data=LPT2269, design=True))

        self.prob.model.pyc_connect_flow('flow_start.Fl_O', 'turbine.Fl_I')

        self.prob.model.set_input_defaults('turbine.Nmech', 1000.0, units='rpm')
        self.prob.model.set_input_defaults('flow_start.MN', 0.0)
        self.prob.model.set_input_defaults('turbine.PR', 4.0)
        self.prob.model.set_input_defaults('turbine.MN', 0.0)
        self.prob.model.set_input_defaults('flow_start.P', 17.0, units='psi')
        self.prob.model.set_input_defaults('flow_start.T', 500.0, units='degR')
        self.prob.model.set_input_defaults('flow_start.W', 100.0, units='lbm/s')
        self.prob.model.set_input_defaults('turbine.eff', 0.9)

        self.prob.setup(check=False, force_alloc_complex=True)
        self.prob.set_solver_print(level=-1)

    def test_case1(self):
        # 4 cases to check against
        for i, data in enumerate(ref_data):

            print()
            print('---- Test Case,', i, '----')

            self.prob['turbine.PR'] = data[h_map['PRdes']]
            self.prob['turbine.Nmech'] = data[h_map['Nmech']]
            self.prob['turbine.eff'] = data[h_map['EffDes']]
            self.prob['turbine.MN'] = data[h_map['Fl_O.MN']]

            # input flowstation
            self.prob['flow_start.P'] = data[h_map['Fl_I.Pt']]
            self.prob['flow_start.T'] = data[h_map['Fl_I.Tt']]
            self.prob['flow_start.W'] = data[h_map['Fl_I.W']]
            self.prob['flow_start.MN'] = data[h_map['Fl_I.MN']]

            self.prob.run_model()

            # check outputs
            tol = 5e-4

            npss = data[h_map['EffDes']]
            pyc  = self.prob['turbine.eff'][0]
            print('EffDes:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_I.s']]
            pyc  = self.prob['flow_start.Fl_O:tot:S'][0]
            print('Fl_I.s:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_I.Tt']]
            pyc  = self.prob['flow_start.Fl_O:tot:T'][0]
            print('Fl_I.Tt:', npss, pyc)
            assert_near_equal(npss, pyc , tol)

            npss = data[h_map['Fl_I.ht']]
            pyc  = self.prob['flow_start.Fl_O:tot:h'][0]
            print('Fl_I.ht:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_I.W']]
            pyc  = self.prob['flow_start.Fl_O:stat:W'][0]
            print('Fl_I.W:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_O.MN']]
            pyc  = self.prob['turbine.MN'][0]
            print('Fl_O.MN:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_O.Pt']]
            pyc  = self.prob['turbine.Fl_O:tot:P'][0]
            print('Fl_O.Pt:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_O.ht']]
            pyc  = self.prob['turbine.Fl_O:tot:h'][0]
            print('Fl_O.ht:', npss, pyc)
            assert_near_equal(npss, pyc, tol)

            npss = data[h_map['Fl_O.Tt']]
            pyc  = self.prob['turbine.Fl_O:tot:T'][0]
            print('Fl_O.Tt:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_O.ht']] - data[h_map['Fl_I.ht']]
            pyc  = self.prob['turbine.Fl_O:tot:h'][0] -self.prob['flow_start.Fl_O:tot:h'][0]
            print('Fl_O.ht - Fl_I.ht:', npss, pyc)
            assert_near_equal(npss , pyc ,tol)

            npss = data[h_map['Fl_O.s']]
            pyc  = self.prob['turbine.Fl_O:tot:S'][0]
            print('Fl_O.s:', npss, pyc)
            assert_near_equal(npss, pyc, tol)

            npss = data[h_map['Power']]
            pyc  = self.prob['turbine.power'][0]
            print('Power:', npss, pyc)
            assert_near_equal(npss, pyc , tol)

            npss = data[h_map['Fl_O.Ps']]
            pyc  = self.prob['turbine.Fl_O:stat:P'][0]
            print('Fl_O.Ps:', npss, pyc)
            assert_near_equal(npss , pyc , tol)

            npss = data[h_map['Fl_O.Ts']]
            pyc  = self.prob['turbine.Fl_O:stat:T'][0]
            print('Fl_O.Ts:', npss, pyc)
            assert_near_equal(npss, pyc, tol)

            npss = data[h_map['effPoly']]
            pyc  = self.prob['turbine.eff_poly'][0]
            print('effPoly:', npss, pyc)
            assert_near_equal(npss, pyc, tol)

            partial_data = self.prob.check_partials(out_stream=None, method='cs', 
                                                    includes=['turbine.*'], excludes=['*.base_thermo.*', '*.mix_fuel.*', '*.thermo_add'])
            assert_check_partials(partial_data, atol=1e-8, rtol=1e-8)

class CorrectedInputsUnitsTestCase(unittest.TestCase):
    """The turbine uses the flow parameter, not the compressor's corrected flow.

    These two conventions are both standard and they are not the same quantity.
    The compressor divides by the standard-day reference conditions, so its Wc
    really is a mass flow in lbm/s. The turbine does not, so its Wp carries
    sqrt(degR)/psi along with it and is not a mass flow at all. NPSS does the
    same, which is why the turbine regression data matches W*sqrt(Tt)/Pt.

    Neither output can be declared honestly, because OpenMDAO units cannot
    express a square root. They are therefore unitless, which makes OpenMDAO
    refuse a conversion instead of silently performing a meaningless one.
    """

    def setUp(self):
        self.prob = Problem()
        self.prob.model.add_subsystem('corrinputs', CorrectedInputsCalc(),
                                      promotes=['*'])
        self.prob.setup(force_alloc_complex=True)
        self.prob.set_solver_print(level=-1)
        # One of the NPSS off-design rows the turbine is validated against.
        self.prob.set_val('W_in', 341.9600, units='lbm/s')
        self.prob.set_val('Tt', 2826.460, units='degR')
        self.prob.set_val('Pt', 56.3503, units='psi')
        self.prob.set_val('Nmech', 9150.0, units='rpm')
        self.prob.run_model()

    def test_flow_parameter_definition(self):
        W = self.prob.get_val('W_in', units='lbm/s').item()
        Tt = self.prob.get_val('Tt', units='degR').item()
        Pt = self.prob.get_val('Pt', units='psi').item()
        Nmech = self.prob.get_val('Nmech', units='rpm').item()

        assert_near_equal(self.prob.get_val('Wp').item(), W * Tt**0.5 / Pt, 1e-10)
        assert_near_equal(self.prob.get_val('Np').item(), Nmech * Tt**-0.5, 1e-10)

        # The NPSS values these reproduce.
        assert_near_equal(self.prob.get_val('Wp').item(), 322.62686, 1e-6)
        assert_near_equal(self.prob.get_val('Np').item(), 172.1075, 1e-6)

    def test_not_compressor_corrected_flow(self):
        """Guard against 'correcting' the turbine to the compressor convention."""
        W = self.prob.get_val('W_in', units='lbm/s').item()
        Tt = self.prob.get_val('Tt', units='degR').item()
        Pt = self.prob.get_val('Pt', units='psi').item()

        corrected = W * (Tt / T_STDeng)**0.5 / (Pt / P_STDeng)
        self.assertNotAlmostEqual(self.prob.get_val('Wp').item(), corrected, places=3)

    def test_outputs_are_unitless(self):
        """A conversion must raise rather than return a meaningless number."""
        for name in ('Wp', 'Np'):
            meta = self.prob.model.get_io_metadata(
                'output', metadata_keys=['units'], includes=f'corrinputs.{name}')
            self.assertIsNone(list(meta.values())[0]['units'])

        with self.assertRaises(ValueError):
            self.prob.get_val('Wp', units='kg/s')
        with self.assertRaises(ValueError):
            self.prob.get_val('Np', units='rad/s')

    def test_partials(self):
        data = self.prob.check_partials(out_stream=None, method='cs')
        assert_check_partials(data, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    np.seterr(divide='warn')
    unittest.main()
