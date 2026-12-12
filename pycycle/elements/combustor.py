""" Class definition for Combustor."""

import numpy as np

import openmdao.api as om

from pycycle.thermo.thermo import Thermo, ThermoAdd

from pycycle.thermo.cea.species_data import Properties, janaf

from pycycle.elements.duct import PressureLoss

from pycycle.flow_in import FlowIn
from pycycle.passthrough import PassThrough
from pycycle.element_base import Element


_HOF_CO2_J_MOL = -393510.0
_HOF_H2O_J_MOL = -241826.0
_J_PER_G_TO_BTU_PER_LBM = 453.59237 / 1055.05585
_DEFAULT_TAB_LHV_BTU_LBM = 19268.0  # implied zero-enthalpy LHV of AIR_JETA_TAB_SPEC


def _default_lhv_btu_lbm(thermo_method, thermo_data, fuel_type):
    """Return the zero-enthalpy equilibrium LHV (Btu/lbm) implied by the thermo spec."""
    if thermo_method == 'CEA' and hasattr(thermo_data, 'reactants') and fuel_type in thermo_data.reactants:
        reactant = thermo_data.reactants[fuel_type]
        mw = sum(count * thermo_data.element_wts[elem] for elem, count in reactant.items())
        if mw > 0.0:
            lhv_j_g = (-reactant.get('C', 0.0) * _HOF_CO2_J_MOL
                       - 0.5 * reactant.get('H', 0.0) * _HOF_H2O_J_MOL) / mw
            return lhv_j_g * _J_PER_G_TO_BTU_PER_LBM
    return _DEFAULT_TAB_LHV_BTU_LBM


class CombustorLoss(om.ExplicitComponent):
    """Adjusts combustor exit total enthalpy for combustion inefficiency and wall heat loss."""

    def initialize(self):
        self.options.declare('default_LHV', default=_DEFAULT_TAB_LHV_BTU_LBM,
                             desc='Default fuel lower heating value in Btu/lbm.')

    def setup(self):
        self.add_input('ht_in', val=1.0, units='Btu/lbm', desc='adiabatic mixed total enthalpy')
        self.add_input('W_out', val=2.0, units='lbm/s', desc='total outgoing mass flow')
        self.add_input('W_fuel', val=0.0, units='lbm/s', desc='fuel mass flow')
        self.add_input('eff', val=1.0, desc='combustion efficiency')
        self.add_input('LHV', val=self.options['default_LHV'], units='Btu/lbm',
                       desc='fuel lower heating value')
        self.add_input('Q_dot', val=0.0, units='Btu/s',
                       desc='heat flow rate into (positive) or out of (negative) the combustor')

        self.add_output('ht_out', val=1.0, units='Btu/lbm', desc='actual outgoing total enthalpy')

        self.declare_partials('ht_out', '*')

    def compute(self, inputs, outputs):
        unburned = (1.0 - inputs['eff']) * inputs['W_fuel'] * inputs['LHV']
        outputs['ht_out'] = inputs['ht_in'] + (inputs['Q_dot'] - unburned) / inputs['W_out']

    def compute_partials(self, inputs, J):
        w_out = inputs['W_out']
        w_fuel = inputs['W_fuel']
        eff = inputs['eff']
        lhv = inputs['LHV']
        net_q = inputs['Q_dot'] - (1.0 - eff) * w_fuel * lhv

        J['ht_out', 'ht_in'] = 1.0
        J['ht_out', 'Q_dot'] = 1.0 / w_out
        J['ht_out', 'eff'] = (w_fuel * lhv) / w_out
        J['ht_out', 'W_fuel'] = -(1.0 - eff) * lhv / w_out
        J['ht_out', 'LHV'] = -(1.0 - eff) * w_fuel / w_out
        J['ht_out', 'W_out'] = -net_q / (w_out**2)


class Combustor(Element):
    """
    A combustor that adds a fuel to an incoming flow mixture and burns it

    --------------
    Flow Stations
    --------------
    Fl_I
    Fl_O

    -------------
    Design
    -------------
        inputs
        --------
        Fl_I:FAR
        dPqP
        MN
        eff
        LHV
        Q_dot
        fuel_h

        outputs
        --------
        Wfuel


    -------------
    Off-Design
    -------------
        inputs
        --------
        Fl_I:FAR
        dPqP
        area
        eff
        LHV
        Q_dot
        fuel_h

        outputs
        --------
        Wfuel

    """

    def initialize(self):

        self.options.declare('statics', default=True,
                             desc='If True, calculate static properties.')
        self.options.declare('fuel_type', default="JP-7",
                             desc='Type of fuel.')
        
        self.default_des_od_conns = [
            #  (design src, off-design target)
            ('Fl_O:stat:area', 'area')
        ]

        super().initialize()

    def pyc_setup_output_ports(self): 

        thermo_method = self.options['thermo_method']
        thermo_data = self.options['thermo_data']
        fuel_type = self.options['fuel_type']


        self.thermo_add_comp = ThermoAdd(method=thermo_method, mix_mode='reactant',
                                         thermo_kwargs={'spec':thermo_data,
                                                        'inflow_composition':self.Fl_I_data['Fl_I'], 
                                                        'mix_composition':fuel_type})
        
        # self.Fl_O_data['Fl_O'] = self.thermo_add_comp.output_port_data()
        self.copy_flow(self.thermo_add_comp, 'Fl_O')

    def setup(self):
        thermo_method = self.options['thermo_method']
        thermo_data = self.options['thermo_data']
        fuel_type = self.options['fuel_type']

        inflow_composition = self.Fl_I_data['Fl_I']
        air_fuel_composition = self.Fl_O_data['Fl_O']
        design = self.options['design']
        statics = self.options['statics']


        # Create combustor flow station
        in_flow = FlowIn(fl_name='Fl_I')
        self.add_subsystem('in_flow', in_flow, promotes=['Fl_I:tot:*', 'Fl_I:stat:*'])

        self.add_subsystem('mix_fuel', self.thermo_add_comp,
                           promotes=['Fl_I:stat:W', ('mix:ratio', 'Fl_I:FAR'), ('mix:h', 'fuel_h'),
                                     'Fl_I:tot:composition', 'Fl_I:tot:h', ('mix:W','Wfuel'), 'Wout'])

        # Pressure loss
        prom_in = [('Pt_in', 'Fl_I:tot:P'),'dPqP']
        self.add_subsystem('p_loss', PressureLoss(), promotes_inputs=prom_in)

        # Combustion inefficiency and casing heat loss
        default_lhv = _default_lhv_btu_lbm(thermo_method, thermo_data, fuel_type)
        self.add_subsystem('e_loss', CombustorLoss(default_LHV=default_lhv),
                           promotes_inputs=['eff', 'LHV', 'Q_dot'])
        self.connect("mix_fuel.mass_avg_h", "e_loss.ht_in")
        self.connect("Wfuel", "e_loss.W_fuel")
        self.connect("Wout", "e_loss.W_out")

        # Calculate vitiated flow station properties
        vit_flow = Thermo(mode='total_hP', fl_name='Fl_O:tot', 
                          method=thermo_method, 
                          thermo_kwargs={'composition':air_fuel_composition, 
                                         'spec':thermo_data})
        self.add_subsystem('vitiated_flow', vit_flow, promotes_outputs=['Fl_O:*'])
        self.connect("e_loss.ht_out", "vitiated_flow.h")
        self.connect("mix_fuel.composition_out", "vitiated_flow.composition")
        self.connect("p_loss.Pt_out","vitiated_flow.P")

        if statics:
            if design:
                # Calculate static properties.

                out_stat = Thermo(mode='static_MN', fl_name='Fl_O:stat', 
                                  method=thermo_method, 
                                  thermo_kwargs={'composition':air_fuel_composition, 
                                                 'spec':thermo_data})
                prom_in = ['MN']
                prom_out = ['Fl_O:stat:*']
                self.add_subsystem('out_stat', out_stat, promotes_inputs=prom_in,
                                   promotes_outputs=prom_out)

                self.connect("mix_fuel.composition_out", "out_stat.composition")
                self.connect('Fl_O:tot:S', 'out_stat.S')
                self.connect('Fl_O:tot:h', 'out_stat.ht')
                self.connect('Fl_O:tot:P', 'out_stat.guess:Pt')
                self.connect('Fl_O:tot:gamma', 'out_stat.guess:gamt')
                self.connect('Wout','out_stat.W')

            else:
                # Calculate static properties.
                out_stat = Thermo(mode='static_A', fl_name='Fl_O:stat', 
                                  method=thermo_method, 
                                  thermo_kwargs={'composition':air_fuel_composition, 
                                                 'spec':thermo_data})
                prom_in = ['area']
                prom_out = ['Fl_O:stat:*']
                self.add_subsystem('out_stat', out_stat, promotes_inputs=prom_in,
                                   promotes_outputs=prom_out)
                self.connect("mix_fuel.composition_out", "out_stat.composition")

                self.connect('Fl_O:tot:S', 'out_stat.S')
                self.connect('Fl_O:tot:h', 'out_stat.ht')
                self.connect('Fl_O:tot:P', 'out_stat.guess:Pt')
                self.connect('Fl_O:tot:gamma', 'out_stat.guess:gamt')
                self.connect('Wout','out_stat.W')

        else:
            self.add_subsystem('W_passthru', PassThrough('Wout', 'Fl_O:stat:W', 1.0, units= "lbm/s"),
                               promotes=['*'])


        super().setup()


if __name__ == "__main__":

    p = om.Problem()
    p.model = om.Group()
    p.model.add_subsystem('comp', MixFuel(), promotes=['*'])

    p.model.add_subsystem('d1', om.IndepVarComp('Fl_I:stat:W', val=1.0, units='lbm/s', desc='weight flow'),
                          promotes=['*'])
    p.model.add_subsystem('d2', om.IndepVarComp('Fl_I:FAR', val=0.2, desc='Fuel to air ratio'), promotes=['*'])
    p.model.add_subsystem('d3', om.IndepVarComp('Fl_I:tot:h', val=1.0, units='Btu/lbm', desc='total enthalpy'),
                          promotes=['*'])
    p.model.add_subsystem('d4', om.IndepVarComp('fuel_Tt', val=518.0, units='degR', desc='fuel temperature'),
                          promotes=['*'])

    p.setup(check=False, force_alloc_complex=True)
    p.run_model()

    p.check_partials(compact_print=True, method='cs')
