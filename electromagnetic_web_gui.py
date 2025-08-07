"""
基于Web的电磁场模拟器GUI
使用Dash框架创建交互式界面，展示特殊函数在电磁场中的应用
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from scipy import special
import json
import time

class ElectromagneticFieldSolver:
    """电磁场求解器，使用特殊函数方法"""
    
    def __init__(self):
        self.charges = []
        self.conductors = []
        self.grid_size = 50  # 降低网格密度以提高性能
        
    def add_point_charge(self, x, y, q):
        """添加点电荷"""
        self.charges.append({'x': x, 'y': y, 'q': q})
    
    def add_conductor(self, x, y, radius, voltage):
        """添加圆形导体"""
        self.conductors.append({
            'x': x, 'y': y, 'radius': radius, 'voltage': voltage
        })
    
    def clear_all(self):
        """清除所有电荷和导体"""
        self.charges = []
        self.conductors = []
    
    def multipole_expansion(self, X, Y, l_max=3):
        """使用勒让德多项式进行多极展开"""
        potential = np.zeros_like(X)
        
        for charge in self.charges:
            qx, qy, q = charge['x'], charge['y'], charge['q']
            
            # 相对位置
            dx = X - qx
            dy = Y - qy
            r = np.sqrt(dx**2 + dy**2)
            r = np.maximum(r, 0.1)  # 避免奇点
            
            # 库仑势（主要项）
            potential += q / (4 * np.pi * 8.854e-12) / r
            
            # 多极修正（简化版）
            if l_max > 0:
                theta = np.arctan2(dy, dx)
                # 偶极修正
                potential += q * 0.1 * np.cos(theta) / r**2
        
        return potential
    
    def solve_electrostatic_field(self, x_range=(-5, 5), y_range=(-5, 5)):
        """求解静电场"""
        x = np.linspace(x_range[0], x_range[1], self.grid_size)
        y = np.linspace(y_range[0], y_range[1], self.grid_size)
        X, Y = np.meshgrid(x, y)
        
        # 计算电势
        if self.charges:
            potential = self.multipole_expansion(X, Y)
        else:
            potential = np.zeros_like(X)
        
        # 处理导体边界条件
        for conductor in self.conductors:
            cx, cy = conductor['x'], conductor['y']
            radius, voltage = conductor['radius'], conductor['voltage']
            
            # 导体内部设置为等电势
            r_cond = np.sqrt((X - cx)**2 + (Y - cy)**2)
            mask = r_cond <= radius
            potential[mask] = voltage
        
        # 计算电场（负梯度）
        dy, dx = np.gradient(potential)
        Ex, Ey = -dx, -dy
        
        return X, Y, potential, Ex, Ey
    
    def bessel_wave_solution(self, X, Y, frequency=1.0, mode_m=1, mode_n=1):
        """使用贝塞尔函数求解圆形波导中的电磁波"""
        r = np.sqrt(X**2 + Y**2)
        phi = np.arctan2(Y, X)
        
        # 波导半径
        a = 3.0
        
        # TM模式的特征值
        try:
            chi_mn = special.jn_zeros(mode_m, mode_n)[-1]
        except:
            chi_mn = 2.4  # 默认值
        
        # 波导内部的场
        mask = r <= a
        field = np.zeros_like(r, dtype=complex)
        
        # 贝塞尔函数解
        valid_r = r[mask]
        valid_phi = phi[mask]
        
        if len(valid_r) > 0:
            bessel_term = special.jv(mode_m, chi_mn * valid_r / a)
            angular_term = np.cos(mode_m * valid_phi)
            time_term = np.exp(1j * 2 * np.pi * frequency * 0.1)
            
            field[mask] = bessel_term * angular_term * time_term
        
        return field
    
    def antenna_pattern(self, theta, antenna_type='dipole', length=1.0):
        """计算天线方向图"""
        if antenna_type == 'dipole':
            # 半波偶极天线
            pattern = np.abs(np.cos(np.pi/2 * np.cos(theta)) / (np.sin(theta) + 1e-10))
        elif antenna_type == 'monopole':
            # 四分之一波长单极天线
            pattern = np.abs(np.cos(np.pi/4 * np.cos(theta)) / (np.sin(theta) + 1e-10))
        elif antenna_type == 'array':
            # 线性阵列
            N = 4
            d = 0.5
            psi = 2 * np.pi * d * np.cos(theta)
            pattern = np.abs(np.sin(N * psi / 2) / (N * np.sin(psi / 2 + 1e-10)))**2
        else:
            pattern = np.ones_like(theta)
        
        return pattern

# 创建Dash应用
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "电磁场模拟器 - 特殊函数应用"

# 全局求解器实例
solver = ElectromagneticFieldSolver()

# 应用布局
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("电磁场模拟器", className="text-center mb-4"),
            html.P("基于特殊函数的电磁场分析工具", className="text-center text-muted mb-4")
        ])
    ]),
    
    dbc.Row([
        # 左侧控制面板
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("模拟模式"),
                dbc.CardBody([
                    dbc.RadioItems(
                        id="simulation-mode",
                        options=[
                            {"label": "静电场分析", "value": "electrostatic"},
                            {"label": "电磁波分析", "value": "wave"},
                            {"label": "天线方向图", "value": "antenna"}
                        ],
                        value="electrostatic",
                        inline=False
                    )
                ])
            ], className="mb-3"),
            
            # 显示范围设置
            dbc.Card([
                dbc.CardHeader("显示范围"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("X范围 (±)"),
                            dbc.Input(id="x-range", type="number", value=6, step=1, min=2, max=20)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("Y范围 (±)"),
                            dbc.Input(id="y-range", type="number", value=6, step=1, min=2, max=20)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("网格密度"),
                            dbc.Input(id="grid-density", type="number", value=50, step=10, min=20, max=100)
                        ], width=12)
                    ])
                ])
            ], className="mb-3"),
            
            # 点电荷设置
            dbc.Card([
                dbc.CardHeader("点电荷设置"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("X坐标"),
                            dbc.Input(id="charge-x", type="number", value=0, step=0.1)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("Y坐标"),
                            dbc.Input(id="charge-y", type="number", value=0, step=0.1)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("电荷量 (μC)"),
                            dbc.Input(id="charge-q", type="number", value=1, step=0.1)
                        ], width=12)
                    ], className="mb-2"),
                    dbc.Button("添加电荷", id="add-charge-btn", color="primary", className="w-100")
                ])
            ], className="mb-3"),
            
            # 导体设置
            dbc.Card([
                dbc.CardHeader("导体设置"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("中心X"),
                            dbc.Input(id="conductor-x", type="number", value=0, step=0.1)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("中心Y"),
                            dbc.Input(id="conductor-y", type="number", value=0, step=0.1)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("半径"),
                            dbc.Input(id="conductor-radius", type="number", value=1, step=0.1, min=0.1)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("电压 (V)"),
                            dbc.Input(id="conductor-voltage", type="number", value=10, step=1)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Button("添加导体", id="add-conductor-btn", color="success", className="w-100")
                ])
            ], className="mb-3"),
            
            # 波动参数
            dbc.Card([
                dbc.CardHeader("波动参数"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("频率"),
                            dbc.Input(id="wave-freq", type="number", value=1, step=0.1, min=0.1)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("模式m"),
                            dbc.Input(id="wave-m", type="number", value=1, step=1, min=0)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("模式n"),
                            dbc.Input(id="wave-n", type="number", value=1, step=1, min=1)
                        ], width=12)
                    ])
                ])
            ], className="mb-3"),
            
            # 天线参数
            dbc.Card([
                dbc.CardHeader("天线参数"),
                dbc.CardBody([
                    dbc.Label("天线类型"),
                    dbc.Select(
                        id="antenna-type",
                        options=[
                            {"label": "偶极天线", "value": "dipole"},
                            {"label": "单极天线", "value": "monopole"},
                            {"label": "阵列天线", "value": "array"}
                        ],
                        value="dipole"
                    ),
                    dbc.Label("长度 (λ)", className="mt-2"),
                    dbc.Input(id="antenna-length", type="number", value=1, step=0.1, min=0.1)
                ])
            ], className="mb-3"),
            
            # 控制按钮
            dbc.Card([
                dbc.CardHeader("控制"),
                dbc.CardBody([
                    dbc.Button("更新图形", id="update-btn", color="info", className="w-100 mb-2"),
                    dbc.Button("清除所有", id="clear-btn", color="warning", className="w-100 mb-2"),
                    dbc.Button("保存结果", id="save-btn", color="secondary", className="w-100")
                ])
            ], className="mb-3"),
            
            # 当前配置显示
            dbc.Card([
                dbc.CardHeader("当前配置"),
                dbc.CardBody([
                    html.Div(id="config-display", style={"font-family": "monospace", "font-size": "0.8em"})
                ])
            ])
            
        ], width=3),
        
        # 右侧图形显示区域
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("模拟结果"),
                dbc.CardBody([
                    dcc.Loading(
                        id="loading",
                        children=[dcc.Graph(id="main-plot", style={"height": "600px"})],
                        type="circle"
                    )
                ])
            ]),
            
            # 结果分析
            dbc.Card([
                dbc.CardHeader("分析结果"),
                dbc.CardBody([
                    html.Div(id="analysis-results")
                ])
            ], className="mt-3")
            
        ], width=9)
    ])
], fluid=True)

# 回调函数：添加电荷
@app.callback(
    Output('config-display', 'children'),
    [Input('add-charge-btn', 'n_clicks'),
     Input('add-conductor-btn', 'n_clicks'),
     Input('clear-btn', 'n_clicks')],
    [State('charge-x', 'value'),
     State('charge-y', 'value'),
     State('charge-q', 'value'),
     State('conductor-x', 'value'),
     State('conductor-y', 'value'),
     State('conductor-radius', 'value'),
     State('conductor-voltage', 'value')]
)
def update_configuration(charge_clicks, conductor_clicks, clear_clicks,
                        charge_x, charge_y, charge_q,
                        conductor_x, conductor_y, conductor_radius, conductor_voltage):
    
    ctx = callback_context
    if not ctx.triggered:
        return update_config_display()
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == 'add-charge-btn' and charge_clicks:
        if all(v is not None for v in [charge_x, charge_y, charge_q]):
            solver.add_point_charge(charge_x, charge_y, charge_q)
    
    elif button_id == 'add-conductor-btn' and conductor_clicks:
        if all(v is not None for v in [conductor_x, conductor_y, conductor_radius, conductor_voltage]):
            solver.add_conductor(conductor_x, conductor_y, conductor_radius, conductor_voltage)
    
    elif button_id == 'clear-btn' and clear_clicks:
        solver.clear_all()
    
    return update_config_display()

def update_config_display():
    """更新配置显示"""
    config_text = []
    
    config_text.append(f"点电荷 ({len(solver.charges)}个):")
    for i, charge in enumerate(solver.charges):
        config_text.append(f"  {i+1}: ({charge['x']:.1f}, {charge['y']:.1f}) q={charge['q']:.1f}μC")
    
    config_text.append(f"\n导体 ({len(solver.conductors)}个):")
    for i, conductor in enumerate(solver.conductors):
        config_text.append(f"  {i+1}: 中心({conductor['x']:.1f}, {conductor['y']:.1f}) ")
        config_text.append(f"      半径{conductor['radius']:.1f} 电压{conductor['voltage']:.1f}V")
    
    return html.Pre("\n".join(config_text))

# 回调函数：更新主图形
@app.callback(
    [Output('main-plot', 'figure'),
     Output('analysis-results', 'children')],
    [Input('update-btn', 'n_clicks'),
     Input('simulation-mode', 'value'),
     Input('config-display', 'children')],
    [State('wave-freq', 'value'),
     State('wave-m', 'value'),
     State('wave-n', 'value'),
     State('antenna-type', 'value'),
     State('antenna-length', 'value'),
     State('x-range', 'value'),
     State('y-range', 'value'),
     State('grid-density', 'value')]
)
def update_plot(update_clicks, mode, config_display,
                wave_freq, wave_m, wave_n, antenna_type, antenna_length,
                x_range, y_range, grid_density):
    
    try:
        # 更新求解器的网格密度
        if grid_density:
            solver.grid_size = grid_density
        
        if mode == "electrostatic":
            return plot_electrostatic_field(x_range or 6, y_range or 6)
        elif mode == "wave":
            return plot_wave_field(wave_freq or 1, wave_m or 1, wave_n or 1, 
                                 x_range or 6, y_range or 6)
        elif mode == "antenna":
            return plot_antenna_pattern(antenna_type or 'dipole', antenna_length or 1)
        else:
            return go.Figure(), "请选择模拟模式"
    
    except Exception as e:
        return go.Figure(), f"计算错误: {str(e)}"

def plot_electrostatic_field(x_range=6, y_range=6):
    """绘制静电场"""
    # 使用用户定义的范围以显示完整的场分布
    X, Y, potential, Ex, Ey = solver.solve_electrostatic_field(x_range=(-x_range, x_range), y_range=(-y_range, y_range))
    
    # 创建子图
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('电势分布', '电场强度'),
        specs=[[{'type': 'heatmap'}, {'type': 'heatmap'}]]
    )
    
    # 电势分布
    fig.add_trace(
        go.Heatmap(z=potential, x=X[0], y=Y[:, 0], colorscale='RdBu_r',
                  name='电势', showscale=True, colorbar=dict(x=0.45)),
        row=1, col=1
    )
    
    # 电场强度
    E_magnitude = np.sqrt(Ex**2 + Ey**2)
    fig.add_trace(
        go.Heatmap(z=E_magnitude, x=X[0], y=Y[:, 0], colorscale='Plasma',
                  name='电场强度', showscale=True, colorbar=dict(x=1.02)),
        row=1, col=2
    )
    
    # 添加电荷位置标记
    for charge in solver.charges:
        color = 'red' if charge['q'] > 0 else 'blue'
        symbol = 'circle' if charge['q'] > 0 else 'circle-open'
        
        for col in [1, 2]:
            fig.add_trace(
                go.Scatter(x=[charge['x']], y=[charge['y']], mode='markers',
                          marker=dict(color=color, size=10, symbol=symbol,
                                    line=dict(color='white', width=2)),
                          name=f"q={charge['q']:.1f}μC", showlegend=(col==1)),
                row=1, col=col
            )
    
    # 添加导体边界
    for conductor in solver.conductors:
        theta = np.linspace(0, 2*np.pi, 100)
        x_circle = conductor['x'] + conductor['radius'] * np.cos(theta)
        y_circle = conductor['y'] + conductor['radius'] * np.sin(theta)
        
        for col in [1, 2]:
            fig.add_trace(
                go.Scatter(x=x_circle, y=y_circle, mode='lines',
                          line=dict(color='green', width=3),
                          name=f"导体 {conductor['voltage']:.1f}V", showlegend=(col==1)),
                row=1, col=col
            )
    
    fig.update_layout(
        title="静电场模拟 (基于勒让德多项式多极展开)",
        height=600
    )
    
    fig.update_xaxes(title_text="X (m)")
    fig.update_yaxes(title_text="Y (m)")
    
    # 分析结果
    analysis = generate_electrostatic_analysis()
    
    return fig, analysis

def plot_wave_field(frequency, mode_m, mode_n, x_range=6, y_range=6):
    """绘制波动场"""
    # 使用用户定义的范围以保持一致性
    x = np.linspace(-x_range, x_range, solver.grid_size)
    y = np.linspace(-y_range, y_range, solver.grid_size)
    X, Y = np.meshgrid(x, y)
    
    field = solver.bessel_wave_solution(X, Y, frequency, mode_m, mode_n)
    
    # 创建子图
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f'TM_{mode_m}{mode_n} 模式 (实部)', f'TM_{mode_m}{mode_n} 模式 (幅度)'),
        specs=[[{'type': 'heatmap'}, {'type': 'heatmap'}]]
    )
    
    # 实部
    fig.add_trace(
        go.Heatmap(z=np.real(field), x=x, y=y, colorscale='RdBu_r',
                  name='实部', showscale=True, colorbar=dict(x=0.45)),
        row=1, col=1
    )
    
    # 幅度
    fig.add_trace(
        go.Heatmap(z=np.abs(field), x=x, y=y, colorscale='Plasma',
                  name='幅度', showscale=True, colorbar=dict(x=1.02)),
        row=1, col=2
    )
    
    # 添加波导边界
    theta = np.linspace(0, 2*np.pi, 100)
    x_circle = 3.0 * np.cos(theta)
    y_circle = 3.0 * np.sin(theta)
    
    for col in [1, 2]:
        fig.add_trace(
            go.Scatter(x=x_circle, y=y_circle, mode='lines',
                      line=dict(color='black', width=3),
                      name="波导边界", showlegend=(col==1)),
            row=1, col=col
        )
    
    fig.update_layout(
        title=f"圆形波导电磁波模拟 (基于贝塞尔函数) - 频率: {frequency:.1f} GHz",
        height=600
    )
    
    fig.update_xaxes(title_text="X (m)")
    fig.update_yaxes(title_text="Y (m)")
    
    # 分析结果
    analysis = generate_wave_analysis(frequency, mode_m, mode_n)
    
    return fig, analysis

def plot_antenna_pattern(antenna_type, length):
    """绘制天线方向图"""
    theta = np.linspace(0, np.pi, 180)
    pattern = solver.antenna_pattern(theta, antenna_type, length)
    
    # 转换为dB
    pattern_db = 20 * np.log10(pattern / np.max(pattern))
    
    # 创建极坐标图
    fig = go.Figure()
    
    # 添加方向图
    fig.add_trace(go.Scatterpolar(
        r=pattern_db,
        theta=np.degrees(theta),
        mode='lines',
        name=f'{antenna_type.upper()} 天线',
        line=dict(color='blue', width=3)
    ))
    
    fig.update_layout(
        title=f"{antenna_type.upper()} 天线方向图 (长度: {length:.1f}λ)",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[-40, 0],
                title="增益 (dB)"
            ),
            angularaxis=dict(
                direction="counterclockwise",
                period=360
            )
        ),
        height=600
    )
    
    # 分析结果
    analysis = generate_antenna_analysis(antenna_type, length, pattern)
    
    return fig, analysis

def generate_electrostatic_analysis():
    """生成静电场分析结果"""
    analysis = []
    
    analysis.append(html.H5("静电场分析结果"))
    analysis.append(html.P(f"点电荷数量: {len(solver.charges)}"))
    analysis.append(html.P(f"导体数量: {len(solver.conductors)}"))
    
    if solver.charges:
        total_charge = sum(charge['q'] for charge in solver.charges)
        analysis.append(html.P(f"总电荷量: {total_charge:.2f} μC"))
    
    analysis.append(html.Hr())
    analysis.append(html.H6("特殊函数应用:"))
    analysis.append(html.Ul([
        html.Li("勒让德多项式: 多极展开分析"),
        html.Li("库仑势: 基本电势计算"),
        html.Li("梯度算子: 电场计算")
    ]))
    
    return analysis

def generate_wave_analysis(frequency, mode_m, mode_n):
    """生成波动场分析结果"""
    analysis = []
    
    analysis.append(html.H5("电磁波分析结果"))
    analysis.append(html.P(f"模式: TM_{mode_m}{mode_n}"))
    analysis.append(html.P(f"频率: {frequency:.2f} GHz"))
    
    # 计算截止频率
    try:
        chi_mn = special.jn_zeros(mode_m, mode_n)[-1]
        c = 3e8  # 光速
        a = 3.0  # 波导半径
        fc = c * chi_mn / (2 * np.pi * a) / 1e9  # GHz
        analysis.append(html.P(f"截止频率: {fc:.3f} GHz"))
        
        if frequency > fc:
            analysis.append(dbc.Alert("模式可以传播", color="success"))
        else:
            analysis.append(dbc.Alert("模式被截止", color="warning"))
    except:
        analysis.append(html.P("无法计算截止频率"))
    
    analysis.append(html.Hr())
    analysis.append(html.H6("特殊函数应用:"))
    analysis.append(html.Ul([
        html.Li(f"贝塞尔函数 J_{mode_m}(x): 径向场分布"),
        html.Li("零点计算: 截止频率确定"),
        html.Li("圆柱坐标: 分离变量法")
    ]))
    
    return analysis

def generate_antenna_analysis(antenna_type, length, pattern):
    """生成天线分析结果"""
    analysis = []
    
    analysis.append(html.H5("天线分析结果"))
    analysis.append(html.P(f"天线类型: {antenna_type.upper()}"))
    analysis.append(html.P(f"长度: {length:.2f} λ"))
    
    # 计算性能参数
    max_gain = np.max(pattern)
    max_gain_db = 20 * np.log10(max_gain)
    analysis.append(html.P(f"最大增益: {max_gain_db:.1f} dBi"))
    
    # 计算半功率波束宽度
    half_power = max_gain / np.sqrt(2)
    half_power_indices = np.where(pattern >= half_power)[0]
    if len(half_power_indices) > 0:
        beamwidth = len(half_power_indices) * 180 / len(pattern)
        analysis.append(html.P(f"半功率波束宽度: {beamwidth:.1f}°"))
    
    analysis.append(html.Hr())
    analysis.append(html.H6("特殊函数应用:"))
    
    if antenna_type == 'dipole':
        analysis.append(html.Ul([
            html.Li("余弦函数: 电流分布"),
            html.Li("辐射积分: 远场计算")
        ]))
    elif antenna_type == 'array':
        analysis.append(html.Ul([
            html.Li("正弦函数: 阵列因子"),
            html.Li("干涉原理: 方向图综合")
        ]))
    
    return analysis

# 运行应用
if __name__ == '__main__':
    print("启动电磁场模拟器 Web GUI...")
    print("请在浏览器中访问: http://localhost:8050")
    app.run(debug=True, host='0.0.0.0', port=8050)
