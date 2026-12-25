import numpy as np
import unittest
import os

import openmdao.api as om
import pycycle.api as pyc
from openmdao.utils.assert_utils import assert_near_equal

from example_cycles.afterburning_turbojet import MPABTurbojet


class DesignTestCase(unittest.TestCase):

    def setUp(self):

        #Set up problem:

        self.prob = om.Problem()

        self.prob.model = mp_abturbojet = MPABTurbojet()

        self.prob.setup()

        #Define the design point
        self.prob.set_val('DESIGN.comp.PR', 13.5),
        self.prob.set_val('DESIGN.comp.eff', 0.83),
        self.prob.set_val('DESIGN.turb.eff', 0.86),
        self.prob.set_val('DESIGN.fc.alt', 0.0, units='ft'),
        self.prob.set_val('DESIGN.fc.MN', 0.000001),
        self.prob.set_val('DESIGN.balance.rhs:FAR', 2370.0, units='degR'),
        self.prob.set_val('DESIGN.balance.rhs:W', 11800.0, units='lbf'),

        # Set initial guesses for balances
        self.prob['DESIGN.balance.FAR'] = 0.0175506829934
        self.prob['DESIGN.balance.W'] = 168.453135137
        self.prob['DESIGN.balance.turb_PR'] = 4.46138725662
        self.prob['DESIGN.fc.balance.Pt'] = 14.6955113159
        self.prob['DESIGN.fc.balance.Tt'] = 518.665288153

        W_guess = [168.0, 225.917, 168.005, 225.917, 166.074, 141.2, 61.70780608, 145.635, 71.53855266, 33.347]
        FAR_guess = [.01755, .016289, .01755, .01629, .0168, .01689, 0.01872827, .016083, 0.01619524, 0.015170]
        Nmech_guess = [8070., 8288.85, 8070, 8288.85, 8197.39, 8181.03, 8902.24164717, 8326.586, 8306.00268554, 8467.2404]
        Pt_guess = [14.696, 22.403, 14.696, 22.403, 15.7034, 13.230, 4.41149502, 14.707, 7.15363767, 3.7009]
        Tt_guess = [518.67, 585.035, 518.67, 585.04, 558.310, 553.409, 422.29146617, 595.796, 589.9425019, 646.8115]
        PR_guess = [4.4613, 4.8185, 4.4613, 4.8185, 4.669, 4.6425, 4.42779036, 4.8803, 4.84652723, 5.11582]

        for i, pt in enumerate(mp_abturbojet.od_pts):

            # initial guesses
            self.prob[pt+'.balance.W'] = W_guess[i]
            self.prob[pt+'.balance.FAR'] = FAR_guess[i]
            self.prob[pt+'.balance.Nmech'] = Nmech_guess[i]
            self.prob[pt+'.fc.balance.Pt'] = Pt_guess[i]
            self.prob[pt+'.fc.balance.Tt'] = Tt_guess[i]
            self.prob[pt+'.turb.PR'] = PR_guess[i]

        self.prob.set_solver_print(level=-1)
        self.prob.set_solver_print(level=2, depth=1)


    def benchmark_case1(self):
        old = np.seterr(divide='raise')

        try:
            self.prob.run_model()
            tol = 1e-5
            print()

            reg_data = 168.040545
            pyc = self.prob['DESIGN.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 13.500
            pyc = self.prob['DESIGN.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0177363266
            pyc = self.prob['DESIGN.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 4.46109572
            pyc = self.prob['DESIGN.balance.turb_PR'][0]
            print('HPT PR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 11800.00602
            pyc = self.prob['DESIGN.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.802713519
            pyc = self.prob['DESIGN.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1189.92087
            pyc = self.prob['DESIGN.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)


            print('#'*10)
            print('# OD1')
            print('#'*10)
            reg_data = 168.040545
            pyc = self.prob['OD1.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 13.500
            pyc = self.prob['OD1.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0177363266
            pyc = self.prob['OD1.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8070.00
            pyc = self.prob['OD1.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 17678.87339
            pyc = self.prob['OD1.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.6144681
            pyc = self.prob['OD1.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1189.92087
            pyc = self.prob['OD1.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)


            print('#'*10)
            print('# OD2')
            print('#'*10)
            reg_data = 225.921782
            pyc = self.prob['OD2.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 11.9700477
            pyc = self.prob['OD2.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0164568119
            pyc = self.prob['OD2.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8288.751672
            pyc = self.prob['OD2.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 23933.0392
            pyc = self.prob['OD2.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.71717723
            pyc = self.prob['OD2.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1280.17614
            pyc = self.prob['OD2.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)


            print('#'*10)
            print('# OD1dry')
            print('#'*10)
            reg_data = 168.040545
            pyc = self.prob['OD1dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 13.500
            pyc = self.prob['OD1dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0177363266
            pyc = self.prob['OD1dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8070.00
            pyc = self.prob['OD1dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 11800.00602
            pyc = self.prob['OD1dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.802713519
            pyc = self.prob['OD1dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1189.92087
            pyc = self.prob['OD1dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print('#'*10)
            print('# OD2dry')
            print('#'*10)
            reg_data = 225.921783
            pyc = self.prob['OD2dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 11.9700477
            pyc = self.prob['OD2dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0164568119
            pyc = self.prob['OD2dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8288.751674
            pyc = self.prob['OD2dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 17199.65139
            pyc = self.prob['OD2dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.08129512
            pyc = self.prob['OD2dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1280.17614
            pyc = self.prob['OD2dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print('#'*10)
            print('# OD3')
            print('#'*10)
            reg_data = 166.017375
            pyc = self.prob['OD3dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 12.525957
            pyc = self.prob['OD3dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0169734086
            pyc = self.prob['OD3dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8197.31763
            pyc = self.prob['OD3dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 13869.14388
            pyc = self.prob['OD3dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.06460966
            pyc = self.prob['OD3dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1243.89417
            pyc = self.prob['OD3dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print('#'*10)
            print('# OD4')
            print('#'*10)
            reg_data = 141.250402
            pyc = self.prob['OD4dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 12.6359254
            pyc = self.prob['OD4dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.017069069
            pyc = self.prob['OD4dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8180.97328
            pyc = self.prob['OD4dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 12591.78921
            pyc = self.prob['OD4dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.05870081
            pyc = self.prob['OD4dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1237.14306
            pyc = self.prob['OD4dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print('#'*10)
            print('# OD5 dry')
            print('#'*10)
            reg_data = 61.7414493
            pyc = self.prob['OD5dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 16.9568071
            pyc = self.prob['OD5dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0189200147
            pyc = self.prob['OD5dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8902.54517
            pyc = self.prob['OD5dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 5109.55084
            pyc = self.prob['OD5dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.930693129
            pyc = self.prob['OD5dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1105.30033
            pyc = self.prob['OD5dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print('#'*10)
            print('# OD6 dry')
            print('#'*10)
            reg_data = 145.651356
            pyc = self.prob['OD6dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 11.7650135
            pyc = self.prob['OD6dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0162512082
            pyc = self.prob['OD6dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8326.43166292
            pyc = self.prob['OD6dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 14060.45818
            pyc = self.prob['OD6dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.07298539
            pyc = self.prob['OD6dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1294.55952
            pyc = self.prob['OD6dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print('#'*10)
            print('# OD7dry')
            print('#'*10)
            reg_data = 71.4967092
            pyc = self.prob['OD7dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 11.8752965
            pyc = self.prob['OD7dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0163624308
            pyc = self.prob['OD7dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8305.89555495
            pyc = self.prob['OD7dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 6923.45719
            pyc = self.prob['OD7dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.06834322
            pyc = self.prob['OD7dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1286.77989
            pyc = self.prob['OD7dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print('#'*10)
            print('# OD8dry')
            print('#'*10)
            reg_data = 33.3645189
            pyc = self.prob['OD8dry.inlet.Fl_O:stat:W'][0]
            print('W:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 10.7397393
            pyc = self.prob['OD8dry.perf.OPR'][0]
            print('OPR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 0.0153249426
            pyc = self.prob['OD8dry.balance.FAR'][0]
            print('Main FAR:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 8466.9052471
            pyc = self.prob['OD8dry.balance.Nmech'][0]
            print('HP Nmech:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 3290.42879
            pyc = self.prob['OD8dry.perf.Fg'][0]
            print('Fg:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1.10009948
            pyc = self.prob['OD8dry.perf.TSFC'][0]
            print('TSFC:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            reg_data = 1359.28246
            pyc = self.prob['OD8dry.comp.Fl_O:tot:T'][0]
            print('Tt3:', pyc, reg_data)
            assert_near_equal(pyc, reg_data, tol)

            print()
        finally:
            np.seterr(**old)

if __name__ == "__main__":
    unittest.main()
