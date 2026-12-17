import hoomd
import time


if __name__ == '__main__':
    # Подключаем GPU девайс (для распараллеливания на NVIDIA)
    gpu = hoomd.device.GPU()
    sim = hoomd.Simulation(device=gpu, seed=200)
    # Буфер для списка взаимодействующих частиц (40% от общего числа)
    nl = hoomd.md.nlist.Cell(buffer = 0.4)    
    
    # Считываем начальную конфигурацию системы
    sim.create_state_from_gsd(filename="input.gsd")
    # При использовании gpu без этой строчки не вычисляется тензор давления!!!
    # sim.always_compute_pressure = True
    # шаг интегрирования (TODO half step hook)
    integrator = hoomd.md.Integrator(dt=0.03)
    # выбираем NVT ансамбль при постоянном объёме
    # Создаем фильтр: все частицы МИНУС частицы типов 'S' и 'X'
    mobile_filter = hoomd.filter.SetDifference(
        hoomd.filter.All(),           # берем все частицы
        hoomd.filter.Type(['S', 'X']) # исключаем типы S и X
    )


    nvt = hoomd.md.methods.ConstantVolume(filter=mobile_filter)
    sim.operations.integrator = integrator
    sim.operations.integrator.methods = [nvt]

    # Параметры DPD взаимодействия между несвязанными бидами
    dpd = hoomd.md.pair.DPD(default_r_cut=1.0, kT=1.0, nlist=nl)
    dpd.params[('A', 'A')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('B', 'B')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('S', 'S')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('X', 'X')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('W', 'W')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('A', 'B')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('A', 'S')] = dict(A=45.0, gamma = 4.5)
    dpd.params[('A', 'X')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('A', 'W')] = dict(A=25.0, gamma = 4.5)

    dpd.params[('B', 'S')] = dict(A=45.0, gamma = 4.5)
    dpd.params[('B', 'X')] = dict(A=25.0, gamma = 4.5)
    dpd.params[('B', 'W')] = dict(A=25.0, gamma = 4.5)

    dpd.params[('S', 'X')] = dict(A=45.0, gamma = 4.5)
    dpd.params[('S', 'W')] = dict(A=45.0, gamma = 4.5)

    dpd.params[('X', 'W')] = dict(A=25.0, gamma = 4.5)
    

    # Гармонический потенциал связей в липидах
    harmonic = hoomd.md.bond.Harmonic()
    # harmonic.params['XA'] = dict(k=128.0, r0=0.69)
    # harmonic.params['AA'] = dict(k=128.0, r0=0.69)
    # harmonic.params['AB'] = dict(k=128.0, r0=0.69)
    # harmonic.params['BB'] = dict(k=128.0, r0=0.69)

    for bond_type in sim.state.bond_types:
        harmonic.params[bond_type] = dict(k=128.0, r0=0.69)
    
    # добавляем все типы сил в итератор
    integrator.forces.append(dpd)
    integrator.forces.append(harmonic)     

    # засекаем секундомер
    t1 = time.time()
    
    # прогоняем free_steps для уравновешивания системы
    # free_steps = 1000
    # sim.run(free_steps)

    # Настройка вывода данных
    n_step = 10000
    trigger = 10
    gsd = hoomd.write.GSD(trigger=trigger, filename="output.gsd")
    sim.operations.writers.append(gsd)    
    sim.run(n_step)
    t2 = time.time()
    print((t2-t1)/n_step)