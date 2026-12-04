import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from fiber_robotics_sim import experiments,models,distributed_inspector as inspector

PARAMS=dict(mode='Rayleigh/OFDR',fiber_length_mm=300.,event_position_mm=140.,event_strength=600.,spatial_spacing_mm=10,sample_rate_hz=50)

@pytest.mark.parametrize('mode',['Rayleigh/OFDR','φ-OTDR / DAS','Brillouin','Raman'])
def test_sample_profile_uses_original_positions_and_units(mode):
    record=experiments.run_distributed_experiment(dict(PARAMS,mode=mode))
    point=inspector.sample(record,3)
    assert point['value']==record['results']['profile_value'][3]
    assert point['position']==record['results']['profile_position_mm'][3]
    space,profile=inspector.figures(record,3)
    assert space.data[0].customdata[3]==3
    assert profile.data[0].y[3]==point['value']
    if mode=='Brillouin':
        assert not record['results']['localization_valid']
        assert len(space.layout.shapes)==2


@pytest.mark.parametrize('rate,count', [(10, 5), (25, 13), (50, 25), (100, 50), (200, 100)])
def test_das_waveform_matches_requested_rate_and_selected_spatial_column(rate, count):
    result,_=models.simulate_distributed_mechanism('φ-OTDR / DAS',300.,140.,600.,rate)
    result=models.decimate_distributed_result(result,10)
    figure=inspector.waveform(result,4)
    np.testing.assert_allclose(figure.data[0].y,result['amplitude'][:,4])
    np.testing.assert_allclose(figure.data[0].x,result['time_s'])
    assert len(result['time_s']) == count
    assert result['time_s'][0] == -0.25 and result['time_s'][-1] < 0.25
    np.testing.assert_allclose(np.diff(result['time_s']), 1/rate)


@pytest.mark.parametrize('rate,peak', [(25, 125/13), (50, 10), (100, 40), (200, 60)])
def test_selected_das_spectrum_reports_fft_bin_of_sampled_carrier(rate, peak):
    result = models.simulate_das_event(300, 140, 60, rate)
    index = np.argmin(np.abs(result['position_mm'] - 140))
    fig = inspector.spectrum(result, index, rate)
    bins, amplitudes = fig.data[0].x, fig.data[0].y
    assert bins[np.argmax(amplitudes)] == pytest.approx(peak)
    assert fig.data[1].x[0] == pytest.approx(peak)
    assert fig.data[1].y[0] == pytest.approx(max(amplitudes))


@pytest.mark.parametrize('rate', [10, 120])
def test_synchronous_sampling_at_sine_nodes_shows_no_event_or_spectral_peak(rate):
    result = models.simulate_das_event(300, 140, 60, rate)
    np.testing.assert_array_equal(result['amplitude'], 0)
    fig = inspector.spectrum(result, 56, rate)
    assert len(fig.data) == 1 and fig.layout.annotations
    record = experiments.run_distributed_experiment(dict(PARAMS, mode='φ-OTDR / DAS', sample_rate_hz=rate))
    assert not record['results']['localization_valid']


def test_das_rate_comparison_uses_the_same_event_and_physical_sample():
    p = dict(PARAMS, mode="φ-OTDR / DAS", fiber_length_mm=410., event_position_mm=230.,
             spatial_spacing_mm=14, sample_rate_hz=100)
    current, _ = models.simulate_distributed_mechanism(p["mode"], 410., 230., 600., 100)
    current = models.decimate_distributed_result(current, 14)
    index = 16
    (low_wave, low_fft), (high_wave, high_fft) = inspector.das_comparison_figures(p, current, index, 200)
    np.testing.assert_allclose(low_wave.data[0].x, high_wave.data[0].x[::2], atol=1e-14)
    np.testing.assert_allclose(low_wave.data[0].y, high_wave.data[0].y[::2], atol=1e-12)
    pos = current["position_mm"][index]
    t = np.arange(100) / 200 - .25
    expected = np.exp(-.5*((pos-230)/16)**2 - .5*(t/.11)**2) * np.sin(2*np.pi*60*t)
    np.testing.assert_allclose(high_wave.data[0].y, expected, atol=1e-12)
    assert (low_fft.data[1].x[0], high_fft.data[1].x[0]) == (40, 60)
    assert (max(low_fft.data[0].x), max(high_fft.data[0].x)) == (50, 100)
    for left, right in ((low_wave, high_wave), (low_fft, high_fft)):
        assert left.layout.xaxis.range == right.layout.xaxis.range
        assert left.layout.yaxis.range == right.layout.yaxis.range
        assert left.layout.xaxis.range and left.layout.yaxis.range


def test_missing_is_not_zero_and_page_switches_mechanism():
    record=experiments.run_distributed_experiment(PARAMS)
    record['results']['profile_value'][0]=float('nan')
    assert inspector.sample(record,0)['value'] is None
    assert inspector.figures(record,0)[1].data[0].y[0] is None
    app=AppTest.from_file('app.py',default_timeout=30).run()
    app.selectbox(key='quick_experiment').set_value('分布式感知').run()
    app.selectbox(key='distributed_preset').set_value('DAS 振动事件')
    app.button(key='load_distributed_preset').click().run()
    assert not app.exception
    assert any(m.value == '140.00 mm' for m in app.metric)
    assert any('40 Hz' in w.value for w in app.warning)
    assert any('distributed_spectrum_view' in chart.proto.id for chart in app.get('plotly_chart'))
    assert app.selectbox(key="das_compare_rate").value == 200
    assert any("distributed_compare_spectrum" in chart.proto.id for chart in app.get("plotly_chart"))
    app.select_slider(key='global_sample_rate').set_value(200).run()
    assert not app.exception
    assert app.selectbox(key="das_compare_rate").value == 100
    app.selectbox(key="das_compare_rate").set_value(10).run()
    assert app.select_slider(key="global_sample_rate").value == 200
    assert app.selectbox(key="das_compare_rate").value == 10
    assert not any('混叠' in w.value for w in app.warning)
    app.select_slider(key='distributed_inspect_index').set_value(4).run()
    assert not app.exception


def test_temperature_only_metrics_render_in_both_languages():
    app = AppTest.from_file('app.py', default_timeout=30).run()
    app.selectbox(key='quick_experiment').set_value('分布式感知').run()
    next(s for s in app.slider if s.label == '真实应变峰值 (με)').set_value(0)
    next(s for s in app.slider if s.label == 'Raman 温度噪声 (°C)').set_value(0).run()
    assert not app.exception
    assert any('假应变' in m.label and m.value == '440 με' for m in app.metric)
    app.button(key='language_toggle').click().run()
    assert not app.exception
    assert any('spurious strain' in m.label and m.value == '0 με' for m in app.metric)
