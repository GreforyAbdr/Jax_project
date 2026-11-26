import numpy as np
import sys, csv, os, gc, pprint
import esr.generation.generator as generator
import esr.generation.simplifier as simplifier
import esr.generation.utils as utils

class DummyComm:
    def Get_rank(self): return 0
    def Get_size(self): return 1
    def Barrier(self): pass
comm = DummyComm()
rank = 0
size = 1

def main(runname, compl, basis_functions, track_memory=False, search_tmax=60, expand_tmax=1, seed=1234):
    # Никаких проверок if runname == ...! Берем то, что передали.
    
    dirname = os.path.abspath(os.path.join(os.path.dirname(generator.__file__), '..', 'function_library'))
    if not os.path.isdir(dirname) and rank == 0: os.mkdir(dirname)
    dirname += '/' + runname + '/'
    if not os.path.isdir(dirname) and rank == 0: os.mkdir(dirname)
    dirname += 'compl_%i/' % compl
    if not os.path.isdir(dirname) and rank == 0: os.mkdir(dirname)

    all_fun, extra_orig = generator.generate_equations(compl, basis_functions, dirname)

    max_param = simplifier.get_max_param(all_fun)
    nparam = simplifier.count_params(all_fun, max_param)
    nextra = len(extra_orig)
    extra_orig = utils.get_match_indexes(all_fun, extra_orig)

    if nextra > 0:
        all_fun[:-nextra], all_sym = simplifier.initial_sympify(all_fun[:-nextra], max_param, track_memory=track_memory)
        all_fun[-nextra:], _ = simplifier.initial_sympify(all_fun[-nextra:], max_param, track_memory=track_memory, save_sympy=False, verbose=False)
    else:
        all_fun, all_sym = simplifier.initial_sympify(all_fun, max_param, track_memory=track_memory)

    if nextra > 0:
        all_fun[-nextra:] = [all_fun[f] for f in extra_orig]

    del extra_orig
    gc.collect()

    all_fun, _, nround = simplifier.do_sympy(all_fun, all_sym, compl, search_tmax, expand_tmax, dirname, track_memory=track_memory)

    uniq, match = utils.get_unique_indexes(all_fun)
    uniq_fun = list(uniq.keys())

    if rank == 0:
        np.random.seed(seed)
        i = np.arange(len(uniq))
        np.random.shuffle(i)
        inv = {i[j]: j for j in range(len(i))}
        uniq_fun = [uniq_fun[ii] for ii in i]
        
        with open(dirname + '/unique_equations_%i.txt' % compl, "w") as f:
            w = 80
            pp = pprint.PrettyPrinter(width=w, stream=f)
            for s in uniq_fun:
                if len(s + '\n') > w / 2:
                    w = 2 * len(s)
                    pp = pprint.PrettyPrinter(width=w, stream=f)
                pp.pprint(s)
    return
