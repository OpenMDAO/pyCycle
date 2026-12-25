"""
Sample script showing how to generate tabular thermodynamic
data for use with tabular thermodynamics

This script generates a pickle file called 'air_jetA.pkl' which is
equivalent to the default tabular thermo data in pyCycle.
Every entry is a CEA solution, about 440,000 in all. Use --processes to share them out.

You can generate a custom pickle file, then provide the path to that file 
as the thermo_spec for tabular therm
"""

import argparse
import multiprocessing
import pickle
import warnings

import numpy as np
import openmdao.api as om

from pycycle.thermo.thermo import Thermo, ThermoAdd
from pycycle.constants import CEA_AIR_COMPOSITION, CEA_AIR_FUEL_COMPOSITION, ALLOWED_THERMOS
from pycycle.thermo.cea.species_data import janaf, wet_air


class TabThermoGenAir(om.Group):

    def initialize(self):
        self.options.declare('thermo_data', default=False,
                              desc='thermodynamic data specific to this element', recordable=False)
        self.options.declare('thermo_method', default='CEA', values=ALLOWED_THERMOS,
                              desc='Method for computing thermodynamic properties')

    def setup(self):

        thermo_data = self.options['thermo_data']
        thermo_method = self.options['thermo_method']

        flow = Thermo(mode='total_TP', fl_name='flow', 
                          method=thermo_method, 
                          thermo_kwargs={'composition':CEA_AIR_COMPOSITION, 
                                         'spec':thermo_data})
        self.add_subsystem('flow', flow, promotes_inputs=['T','P'],
                                        promotes_outputs=['flow:*'])

        self.set_input_defaults('T', val=273.15, units='degK')
        self.set_input_defaults('P', val=101325, units='Pa')


class TabThermoGenAirFuel(om.Group):

    def initialize(self):
        self.options.declare('fuel_type', default="Jet-A(g)",
                             desc='Type of fuel.')
        self.options.declare('thermo_data', default=False,
                              desc='thermodynamic data specific to this element', recordable=False)
        self.options.declare('thermo_method', default='CEA', values=ALLOWED_THERMOS,
                              desc='Method for computing thermodynamic properties')


    def setup(self):

        fuel_type = self.options['fuel_type']
        thermo_data = self.options['thermo_data']
        thermo_method = self.options['thermo_method']

        # Compute mixed air-fuel composition
        self.thermo_add_comp = ThermoAdd(method=thermo_method, mix_mode='reactant',
                                         thermo_kwargs={'spec':thermo_data,
                                                        'inflow_composition':CEA_AIR_COMPOSITION, 
                                                        'mix_composition':fuel_type})
        self.add_subsystem('mix_fuel', self.thermo_add_comp,
                           promotes=[('Fl_I:stat:W','W'), ('mix:ratio', 'FAR'), ('Fl_I:tot:composition','composition'),
                                     ('Fl_I:tot:h','h'), ('mix:W','Wfuel'), 'Wout'])

        # Compute properties of air-fuel mixture
        vit_flow = Thermo(mode='total_TP', fl_name='flow', 
                          method=thermo_method, 
                          thermo_kwargs={'composition':CEA_AIR_FUEL_COMPOSITION, 
                                         'spec':thermo_data})
        self.add_subsystem('vitiated_flow', vit_flow, promotes_inputs=['T','P'],
                                        promotes_outputs=['flow:*'])
        self.connect("mix_fuel.composition_out", "vitiated_flow.composition")

        self.set_input_defaults('W', val=1.0, units='kg/s')
        self.set_input_defaults('FAR', val=0.02)
        self.set_input_defaults('T', val=273.15, units='degK')
        self.set_input_defaults('P', val=101325, units='Pa')


FIELD_UNITS = {'h': 'J/kg', 'S': 'J/kg/degK', 'gamma': None, 'Cp': 'J/kg/degK',
               'Cv': 'J/kg/degK', 'rho': 'kg/m**3', 'R': 'J/kg/degK'}

# The lookup is linear, so the points are placed where the properties curve most.
# FAR: the entropy of mixing curves sharply near zero, so the spacing starts small and grows.
# P, T: entropy varies with the logarithm of both.
FAR_range = 0.05 * np.linspace(0.0, 1.0, num=16)**1.5
P_range = np.logspace(0, 7, num=183)  # Pa
T_range = np.geomspace(100, 3500, num=150)  # degK


def solve_FAR(FAR):
    """Return the CEA properties at one fuel-air ratio, with shape (field, P, T)."""
    # Trace species held at their lower bounds stall the solver at many points and it warns each
    # time. Those solutions are good, with residuals below 2e-4, so check the residual instead.
    warnings.filterwarnings('ignore', category=om.SolverWarning)

    p = om.Problem()
    if FAR == 0:
        p.model = TabThermoGenAir(thermo_data=janaf, thermo_method='CEA')
    else:
        p.model = TabThermoGenAirFuel(fuel_type='Jet-A(g)', thermo_data=wet_air, thermo_method='CEA')

    p.setup(check=False)
    p.set_solver_print(level=-1)
    if FAR != 0:
        p['FAR'] = FAR

    data = np.empty((len(FIELD_UNITS), len(P_range), len(T_range)))
    for j, P in enumerate(P_range):
        p['P'] = P
        for k, T in enumerate(T_range):
            p['T'] = T
            p.run_model()
            residual = p.model._residuals.get_norm()
            if not residual < 1e-3:
                raise RuntimeError(f'CEA did not converge at FAR={FAR}, P={P} Pa, T={T} degK '
                                   f'(residual {residual:.1e})')
            data[:, j, k] = [p.get_val(f'flow:{name}', units=units)[0]
                             for name, units in FIELD_UNITS.items()]

    print(f'FAR {FAR:.5f} done', flush=True)
    return data


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Generate air_jetA.pkl from CEA solutions.')
    parser.add_argument('--processes', type=int, default=1, help='number of worker processes')
    args = parser.parse_args()

    with multiprocessing.Pool(args.processes) as pool:
        data = np.array(pool.map(solve_FAR, FAR_range, chunksize=1))

    thermo_data_dict = {'T': T_range, 'P': P_range, 'FAR': FAR_range}
    for i, name in enumerate(FIELD_UNITS):
        thermo_data_dict[name] = data[:, i].copy()

    with open('air_jetA.pkl', 'wb') as f:
        pickle.dump(thermo_data_dict, f)
