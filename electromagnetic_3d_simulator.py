"""
三维电磁场模拟器
基于特殊函数的三维电磁场分析工具
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from scipy import special
from scipy.spatial import distance_matrix
import json
import time

class ElectromagneticField3D:
    """三维电磁场求解器"""
    
    def __init__(self):
        self.charges = []  # 点电荷
        self.conductors = []  # 导体
        self.current_loops = []  # 电流环
        self.grid_size = 30  # 3D网格密度 (减少以提高性能)
        self.wave_sources = []  # 波源
        
    def add_point_charge(self, x, y, z, q):
        """添加三维点电荷"""
        self.charges.append({'x': x, 'y': y, 'z': z, 'q': q})
    
    def add_conductor_sphere(self, x, y, z, radius, voltage):
        """添加球形导体"""
        self.conductors.append({
            'x': x, 'y': y, 'z': z, 'radius': radius, 
            'voltage': voltage, 'type': 'sphere'
        })
    
    def add_conductor_cylinder(self, x, y, z, radius, height, voltage):
        """添加圆柱形导体"""
        self.conductors.append({
            'x': x, 'y': y, 'z': z, 'radius': radius, 
            'height': height, 'voltage': voltage, 'type': 'cylinder'
        })
    
    def add_current_loop(self, x, y, z, radius, current, axis='z'):
        """添加电流环"""
        self.current_loops.append({
            'x': x, 'y': y, 'z': z, 'radius': radius,
            'current': current, 'axis': axis
        })
    
    def add_wave_source(self, x, y, z, frequency, amplitude=1.0):
        """添加电磁波源"""
        self.wave_sources.append({
            'x': x, 'y': y, 'z': z, 'frequency': frequency,
            'amplitude': amplitude
        })
    
    def clear_all(self):
        """清除所有元素"""
        self.charges = []
        self.conductors = []
        self.current_loops = []
        self.wave_sources = []
    
    def solve_3d_electrostatic_field(self, x_range=(-5, 5), y_range=(-5, 5), z_range=(-5, 5)):
        """求解三维静电场"""
        x = np.linspace(x_range[0], x_range[1], self.grid_size)
        y = np.linspace(y_range[0], y_range[1], self.grid_size)
        z = np.linspace(z_range[0], z_range[1], self.grid_size)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # 初始化电势
        potential = np.zeros_like(X)
        
        # 计算点电荷贡献
        for charge in self.charges:
            qx, qy, qz, q = charge['x'], charge['y'], charge['z'], charge['q']
            
            # 距离计算
            dx = X - qx
            dy = Y - qy
            dz = Z - qz
            r = np.sqrt(dx**2 + dy**2 + dz**2)
            r = np.maximum(r, 0.1)  # 避免奇点
            
            # 库仑势
            k = 8.99e9  # 库仑常数
            potential += k * q * 1e-6 / r  # 转换微库伦
        
        # 处理球形导体边界条件
        for conductor in self.conductors:
            if conductor['type'] == 'sphere':
                cx, cy, cz = conductor['x'], conductor['y'], conductor['z']
                radius, voltage = conductor['radius'], conductor['voltage']
                
                r_cond = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)
                mask = r_cond <= radius
                potential[mask] = voltage
        
        # 计算电场（负梯度）
        dz_grad, dy_grad, dx_grad = np.gradient(potential)
        Ex, Ey, Ez = -dx_grad, -dy_grad, -dz_grad
        
        return X, Y, Z, potential, Ex, Ey, Ez
    
    def solve_3d_magnetic_field(self, x_range=(-5, 5), y_range=(-5, 5), z_range=(-5, 5)):
        """求解三维磁场（基于毕奥-萨伐尔定律）"""
        x = np.linspace(x_range[0], x_range[1], self.grid_size)
        y = np.linspace(y_range[0], y_range[1], self.grid_size)
        z = np.linspace(z_range[0], z_range[1], self.grid_size)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # 初始化磁场
        Bx = np.zeros_like(X)
        By = np.zeros_like(Y)
        Bz = np.zeros_like(Z)
        
        mu0 = 4 * np.pi * 1e-7  # 磁导率
        
        for loop in self.current_loops:
            cx, cy, cz = loop['x'], loop['y'], loop['z']
            radius, current = loop['radius'], loop['current']
            axis = loop['axis']
            
            # 圆形电流环的磁场计算（简化版）
            if axis == 'z':
                # Z轴方向的电流环
                rho = np.sqrt((X - cx)**2 + (Y - cy)**2)
                z_rel = Z - cz
                
                # 轴向磁场（在环中心轴上）
                mask_axis = rho < 0.1
                r_total = np.sqrt(rho**2 + z_rel**2)
                r_total = np.maximum(r_total, 0.1)
                
                # 简化的轴向磁场公式
                Bz += mu0 * current * radius**2 / (2 * (radius**2 + z_rel**2)**(3/2))
        
        return X, Y, Z, Bx, By, Bz
    
    def solve_3d_wave_field(self, frequency=1e9, time=0, x_range=(-5, 5), y_range=(-5, 5), z_range=(-5, 5)):
        """求解三维电磁波场"""
        x = np.linspace(x_range[0], x_range[1], self.grid_size)
        y = np.linspace(y_range[0], y_range[1], self.grid_size)
        z = np.linspace(z_range[0], z_range[1], self.grid_size)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # 波数
        c = 3e8  # 光速
        k = 2 * np.pi * frequency / c
        omega = 2 * np.pi * frequency
        
        # 初始化场
        Ex = np.zeros_like(X, dtype=complex)
        Ey = np.zeros_like(Y, dtype=complex)
        Ez = np.zeros_like(Z, dtype=complex)
        
        for source in self.wave_sources:
            sx, sy, sz = source['x'], source['y'], source['z']
            amplitude = source['amplitude']
            
            # 距离
            r = np.sqrt((X - sx)**2 + (Y - sy)**2 + (Z - sz)**2)
            r = np.maximum(r, 0.1)
            
            # 球面波解
            phase = k * r - omega * time
            wave_factor = amplitude * np.exp(1j * phase) / r
            
            # 偶极辐射模式（简化）
            theta = np.arccos((Z - sz) / r)
            sin_theta = np.sin(theta)
            
            # 电场分量（横电磁波）
            Ex += wave_factor * sin_theta * np.cos(np.arctan2(Y - sy, X - sx))
            Ey += wave_factor * sin_theta * np.sin(np.arctan2(Y - sy, X - sx))
        
        return X, Y, Z, Ex, Ey, Ez
    
    def spherical_harmonics_expansion(self, X, Y, Z, l_max=3):
        """球谐函数展开（用于复杂几何）"""
        potential = np.zeros_like(X)
        
        for charge in self.charges:
            qx, qy, qz, q = charge['x'], charge['y'], charge['z'], charge['q']
            
            # 相对坐标
            dx, dy, dz = X - qx, Y - qy, Z - qz
            r = np.sqrt(dx**2 + dy**2 + dz**2)
            r = np.maximum(r, 0.1)
            
            # 球坐标
            theta = np.arccos(dz / r)
            phi = np.arctan2(dy, dx)
            
            # 主要项（l=0）
            potential += q / (4 * np.pi * 8.854e-12) / r
            
            # 多极展开项
            for l in range(1, l_max + 1):
                for m in range(-l, l + 1):
                    # 球谐函数（简化实现）
                    if m == 0:
                        Ylm = special.lpmv(0, l, np.cos(theta))
                    else:
                        Ylm = special.sph_harm(m, l, phi, theta)
                    
                    # 多极系数（简化）
                    A_lm = q * 0.1 / (l + 1)
                    potential += A_lm * np.real(Ylm) / r**(l + 1)
        
        return potential

# 创建3D应用
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "三维电磁场模拟器"

# 全局求解器实例
solver_3d = ElectromagneticField3D()

# 应用布局
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("三维电磁场模拟器", className="text-center mb-4"),
            html.P("基于特殊函数的三维电磁场分析工具", className="text-center text-muted mb-4")
        ])
    ]),
    
    dbc.Row([
        # 左侧控制面板
        dbc.Col([
            # 模拟模式选择
            dbc.Card([
                dbc.CardHeader("3D模拟模式"),
                dbc.CardBody([
                    dbc.RadioItems(
                        id="simulation-mode-3d",
                        options=[
                            {"label": "三维静电场", "value": "electrostatic_3d"},
                            {"label": "三维磁场", "value": "magnetic_3d"},
                            {"label": "三维电磁波", "value": "wave_3d"},
                            {"label": "天线辐射场", "value": "antenna_3d"}
                        ],
                        value="electrostatic_3d",
                        inline=False
                    )
                ])
            ], className="mb-3"),
            
            # 3D显示设置
            dbc.Card([
                dbc.CardHeader("3D显示设置"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("X范围 (±)"),
                            dbc.Input(id="x-range-3d", type="number", value=5, step=1, min=2, max=15)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("Y范围 (±)"),
                            dbc.Input(id="y-range-3d", type="number", value=5, step=1, min=2, max=15)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("Z范围 (±)"),
                            dbc.Input(id="z-range-3d", type="number", value=5, step=1, min=2, max=15)
                        ], width=4)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("网格密度"),
                            dbc.Input(id="grid-density-3d", type="number", value=20, step=5, min=10, max=40)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("切片位置 (Z)"),
                            dbc.Input(id="slice-z", type="number", value=0, step=0.5)
                        ], width=6)
                    ])
                ])
            ], className="mb-3"),
            
            # 3D点电荷设置
            dbc.Card([
                dbc.CardHeader("3D点电荷设置"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("X坐标"),
                            dbc.Input(id="charge-x-3d", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("Y坐标"),
                            dbc.Input(id="charge-y-3d", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("Z坐标"),
                            dbc.Input(id="charge-z-3d", type="number", value=0, step=0.5)
                        ], width=4)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("电荷量 (μC)"),
                            dbc.Input(id="charge-q-3d", type="number", value=1, step=0.1)
                        ], width=12)
                    ], className="mb-2"),
                    dbc.Button("添加3D电荷", id="add-charge-3d-btn", color="primary", className="w-100")
                ])
            ], className="mb-3"),
            
            # 3D导体设置
            dbc.Card([
                dbc.CardHeader("3D导体设置"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("导体类型"),
                            dbc.Select(
                                id="conductor-type-3d",
                                options=[
                                    {"label": "球形", "value": "sphere"},
                                    {"label": "圆柱形", "value": "cylinder"}
                                ],
                                value="sphere"
                            )
                        ], width=12)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("中心X"),
                            dbc.Input(id="conductor-x-3d", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("中心Y"),
                            dbc.Input(id="conductor-y-3d", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("中心Z"),
                            dbc.Input(id="conductor-z-3d", type="number", value=0, step=0.5)
                        ], width=4)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("半径"),
                            dbc.Input(id="conductor-radius-3d", type="number", value=1, step=0.1, min=0.1)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("高度 (仅圆柱)"),
                            dbc.Input(id="conductor-height-3d", type="number", value=2, step=0.1, min=0.1)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("电压 (V)"),
                            dbc.Input(id="conductor-voltage-3d", type="number", value=10, step=1)
                        ], width=12)
                    ], className="mb-2"),
                    dbc.Button("添加3D导体", id="add-conductor-3d-btn", color="success", className="w-100")
                ])
            ], className="mb-3"),
            
            # 电流环设置
            dbc.Card([
                dbc.CardHeader("电流环设置"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("中心X"),
                            dbc.Input(id="loop-x", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("中心Y"),
                            dbc.Input(id="loop-y", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("中心Z"),
                            dbc.Input(id="loop-z", type="number", value=0, step=0.5)
                        ], width=4)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("半径"),
                            dbc.Input(id="loop-radius", type="number", value=1, step=0.1, min=0.1)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("电流 (A)"),
                            dbc.Input(id="loop-current", type="number", value=1, step=0.1)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("轴向"),
                            dbc.Select(
                                id="loop-axis",
                                options=[
                                    {"label": "Z轴", "value": "z"},
                                    {"label": "X轴", "value": "x"},
                                    {"label": "Y轴", "value": "y"}
                                ],
                                value="z"
                            )
                        ], width=12)
                    ], className="mb-2"),
                    dbc.Button("添加电流环", id="add-loop-btn", color="info", className="w-100")
                ])
            ], className="mb-3"),
            
            # 波源设置
            dbc.Card([
                dbc.CardHeader("3D波源设置"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("源X"),
                            dbc.Input(id="wave-source-x", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("源Y"),
                            dbc.Input(id="wave-source-y", type="number", value=0, step=0.5)
                        ], width=4),
                        dbc.Col([
                            dbc.Label("源Z"),
                            dbc.Input(id="wave-source-z", type="number", value=0, step=0.5)
                        ], width=4)
                    ], className="mb-2"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("频率 (GHz)"),
                            dbc.Input(id="wave-frequency-3d", type="number", value=1, step=0.1, min=0.1)
                        ], width=6),
                        dbc.Col([
                            dbc.Label("幅度"),
                            dbc.Input(id="wave-amplitude", type="number", value=1, step=0.1, min=0.1)
                        ], width=6)
                    ], className="mb-2"),
                    dbc.Button("添加波源", id="add-wave-source-btn", color="warning", className="w-100")
                ])
            ], className="mb-3"),
            
            # 控制按钮
            dbc.Card([
                dbc.CardHeader("3D控制"),
                dbc.CardBody([
                    dbc.Button("更新3D图形", id="update-3d-btn", color="info", className="w-100 mb-2"),
                    dbc.Button("清除所有", id="clear-3d-btn", color="warning", className="w-100 mb-2"),
                    dbc.Button("导出数据", id="export-3d-btn", color="secondary", className="w-100")
                ])
            ], className="mb-3"),
            
            # 当前3D配置显示
            dbc.Card([
                dbc.CardHeader("当前3D配置"),
                dbc.CardBody([
                    html.Div(id="config-display-3d", style={"font-family": "monospace", "font-size": "0.8em"})
                ])
            ])
            
        ], width=4),
        
        # 右侧3D图形显示区域
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("3D模拟结果"),
                dbc.CardBody([
                    dcc.Loading(
                        id="loading-3d",
                        children=[dcc.Graph(id="main-plot-3d", style={"height": "700px"})],
                        type="circle"
                    )
                ])
            ]),
            
            # 3D分析结果
            dbc.Card([
                dbc.CardHeader("3D分析结果"),
                dbc.CardBody([
                    html.Div(id="analysis-results-3d")
                ])
            ], className="mt-3")
            
        ], width=8)
    ])
], fluid=True)

# 回调函数：更新3D配置
@app.callback(
    Output('config-display-3d', 'children'),
    [Input('add-charge-3d-btn', 'n_clicks'),
     Input('add-conductor-3d-btn', 'n_clicks'),
     Input('add-loop-btn', 'n_clicks'),
     Input('add-wave-source-btn', 'n_clicks'),
     Input('clear-3d-btn', 'n_clicks')],
    [State('charge-x-3d', 'value'), State('charge-y-3d', 'value'), State('charge-z-3d', 'value'), State('charge-q-3d', 'value'),
     State('conductor-x-3d', 'value'), State('conductor-y-3d', 'value'), State('conductor-z-3d', 'value'),
     State('conductor-radius-3d', 'value'), State('conductor-height-3d', 'value'), State('conductor-voltage-3d', 'value'),
     State('conductor-type-3d', 'value'),
     State('loop-x', 'value'), State('loop-y', 'value'), State('loop-z', 'value'),
     State('loop-radius', 'value'), State('loop-current', 'value'), State('loop-axis', 'value'),
     State('wave-source-x', 'value'), State('wave-source-y', 'value'), State('wave-source-z', 'value'),
     State('wave-frequency-3d', 'value'), State('wave-amplitude', 'value')]
)
def update_3d_configuration(charge_clicks, conductor_clicks, loop_clicks, wave_clicks, clear_clicks,
                           charge_x, charge_y, charge_z, charge_q,
                           conductor_x, conductor_y, conductor_z, conductor_radius, conductor_height, conductor_voltage, conductor_type,
                           loop_x, loop_y, loop_z, loop_radius, loop_current, loop_axis,
                           wave_x, wave_y, wave_z, wave_freq, wave_amp):
    
    ctx = callback_context
    if not ctx.triggered:
        return update_3d_config_display()
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if button_id == 'add-charge-3d-btn' and charge_clicks:
        if all(v is not None for v in [charge_x, charge_y, charge_z, charge_q]):
            solver_3d.add_point_charge(charge_x, charge_y, charge_z, charge_q)
    
    elif button_id == 'add-conductor-3d-btn' and conductor_clicks:
        if conductor_type == 'sphere':
            if all(v is not None for v in [conductor_x, conductor_y, conductor_z, conductor_radius, conductor_voltage]):
                solver_3d.add_conductor_sphere(conductor_x, conductor_y, conductor_z, conductor_radius, conductor_voltage)
        elif conductor_type == 'cylinder':
            if all(v is not None for v in [conductor_x, conductor_y, conductor_z, conductor_radius, conductor_height, conductor_voltage]):
                solver_3d.add_conductor_cylinder(conductor_x, conductor_y, conductor_z, conductor_radius, conductor_height, conductor_voltage)
    
    elif button_id == 'add-loop-btn' and loop_clicks:
        if all(v is not None for v in [loop_x, loop_y, loop_z, loop_radius, loop_current]):
            solver_3d.add_current_loop(loop_x, loop_y, loop_z, loop_radius, loop_current, loop_axis)
    
    elif button_id == 'add-wave-source-btn' and wave_clicks:
        if all(v is not None for v in [wave_x, wave_y, wave_z, wave_freq]):
            wave_amp = wave_amp or 1.0
            solver_3d.add_wave_source(wave_x, wave_y, wave_z, wave_freq * 1e9, wave_amp)
    
    elif button_id == 'clear-3d-btn' and clear_clicks:
        solver_3d.clear_all()
    
    return update_3d_config_display()

def update_3d_config_display():
    """更新3D配置显示"""
    config_text = []
    
    config_text.append(f"3D点电荷 ({len(solver_3d.charges)}个):")
    for i, charge in enumerate(solver_3d.charges):
        config_text.append(f"  {i+1}: ({charge['x']:.1f}, {charge['y']:.1f}, {charge['z']:.1f}) q={charge['q']:.1f}μC")
    
    config_text.append(f"\n3D导体 ({len(solver_3d.conductors)}个):")
    for i, conductor in enumerate(solver_3d.conductors):
        if conductor['type'] == 'sphere':
            config_text.append(f"  {i+1}: 球形 中心({conductor['x']:.1f}, {conductor['y']:.1f}, {conductor['z']:.1f})")
            config_text.append(f"      半径{conductor['radius']:.1f} 电压{conductor['voltage']:.1f}V")
        elif conductor['type'] == 'cylinder':
            config_text.append(f"  {i+1}: 圆柱 中心({conductor['x']:.1f}, {conductor['y']:.1f}, {conductor['z']:.1f})")
            config_text.append(f"      半径{conductor['radius']:.1f} 高度{conductor['height']:.1f} 电压{conductor['voltage']:.1f}V")
    
    config_text.append(f"\n电流环 ({len(solver_3d.current_loops)}个):")
    for i, loop in enumerate(solver_3d.current_loops):
        config_text.append(f"  {i+1}: 中心({loop['x']:.1f}, {loop['y']:.1f}, {loop['z']:.1f})")
        config_text.append(f"      半径{loop['radius']:.1f} 电流{loop['current']:.1f}A 轴向{loop['axis']}")
    
    config_text.append(f"\n波源 ({len(solver_3d.wave_sources)}个):")
    for i, source in enumerate(solver_3d.wave_sources):
        config_text.append(f"  {i+1}: ({source['x']:.1f}, {source['y']:.1f}, {source['z']:.1f})")
        config_text.append(f"      频率{source['frequency']/1e9:.1f}GHz 幅度{source['amplitude']:.1f}")
    
    return html.Pre("\n".join(config_text))

# 回调函数：更新3D主图形
@app.callback(
    [Output('main-plot-3d', 'figure'),
     Output('analysis-results-3d', 'children')],
    [Input('update-3d-btn', 'n_clicks'),
     Input('simulation-mode-3d', 'value'),
     Input('config-display-3d', 'children')],
    [State('x-range-3d', 'value'), State('y-range-3d', 'value'), State('z-range-3d', 'value'),
     State('grid-density-3d', 'value'), State('slice-z', 'value'),
     State('wave-frequency-3d', 'value')]
)
def update_3d_plot(update_clicks, mode, config_display,
                   x_range, y_range, z_range, grid_density, slice_z, wave_freq):
    
    try:
        # 更新求解器的网格密度
        if grid_density:
            solver_3d.grid_size = grid_density
        
        # 使用默认值
        x_range = x_range or 5
        y_range = y_range or 5
        z_range = z_range or 5
        slice_z = slice_z or 0
        
        if mode == "electrostatic_3d":
            return plot_3d_electrostatic_field(x_range, y_range, z_range, slice_z)
        elif mode == "magnetic_3d":
            return plot_3d_magnetic_field(x_range, y_range, z_range, slice_z)
        elif mode == "wave_3d":
            return plot_3d_wave_field(wave_freq or 1, x_range, y_range, z_range, slice_z)
        elif mode == "antenna_3d":
            return plot_3d_antenna_pattern()
        else:
            return go.Figure(), "请选择3D模拟模式"
    
    except Exception as e:
        return go.Figure(), f"3D计算错误: {str(e)}"

def plot_3d_electrostatic_field(x_range=5, y_range=5, z_range=5, slice_z=0):
    """绘制三维静电场"""
    X, Y, Z, potential, Ex, Ey, Ez = solver_3d.solve_3d_electrostatic_field(
        x_range=(-x_range, x_range), 
        y_range=(-y_range, y_range), 
        z_range=(-z_range, z_range)
    )
    
    # 创建子图
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=['3D电势分布', 'Z切片电势', '3D电荷分布', '电场向量'],
        specs=[[{'type': 'scatter3d'}, {'type': 'heatmap'}],
               [{'type': 'scatter3d'}, {'type': 'scatter3d'}]]
    )
    
    # 找到最接近slice_z的索引
    z_index = np.argmin(np.abs(Z[0, 0, :] - slice_z))
    
    # 1. 3D电势分布（等势面）
    potential_levels = np.linspace(np.min(potential), np.max(potential), 5)
    for level in potential_levels[1:-1]:  # 跳过极值
        try:
            from skimage import measure
            verts, faces, _, _ = measure.marching_cubes(potential, level)
            x_verts = np.interp(verts[:, 0], range(len(X[:, 0, 0])), X[:, 0, 0])
            y_verts = np.interp(verts[:, 1], range(len(Y[0, :, 0])), Y[0, :, 0])
            z_verts = np.interp(verts[:, 2], range(len(Z[0, 0, :])), Z[0, 0, :])
            
            fig.add_trace(
                go.Mesh3d(x=x_verts, y=y_verts, z=z_verts,
                         i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                         opacity=0.3, name=f'V={level:.1f}V'),
                row=1, col=1
            )
        except:
            # 如果没有skimage，使用简化显示
            pass
    
    # 2. Z切片电势分布
    potential_slice = potential[:, :, z_index]
    fig.add_trace(
        go.Heatmap(z=potential_slice, x=X[:, 0, 0], y=Y[0, :, 0],
                  colorscale='RdBu_r', name='电势切片'),
        row=1, col=2
    )
    
    # 3. 3D电荷分布
    for charge in solver_3d.charges:
        color = 'red' if charge['q'] > 0 else 'blue'
        size = min(abs(charge['q']) * 5 + 5, 20)
        
        fig.add_trace(
            go.Scatter3d(x=[charge['x']], y=[charge['y']], z=[charge['z']],
                        mode='markers',
                        marker=dict(color=color, size=size),
                        name=f"q={charge['q']:.1f}μC"),
            row=2, col=1
        )
    
    # 添加导体
    for conductor in solver_3d.conductors:
        if conductor['type'] == 'sphere':
            # 绘制球形导体
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x_sphere = conductor['x'] + conductor['radius'] * np.outer(np.cos(u), np.sin(v))
            y_sphere = conductor['y'] + conductor['radius'] * np.outer(np.sin(u), np.sin(v))
            z_sphere = conductor['z'] + conductor['radius'] * np.outer(np.ones(np.size(u)), np.cos(v))
            
            fig.add_trace(
                go.Surface(x=x_sphere, y=y_sphere, z=z_sphere,
                          opacity=0.7, colorscale='Viridis',
                          name=f"导体 {conductor['voltage']:.1f}V"),
                row=2, col=1
            )
    
    # 4. 电场向量（在切片上）
    step = max(1, solver_3d.grid_size // 10)  # 减少箭头密度
    x_vec = X[::step, ::step, z_index].flatten()
    y_vec = Y[::step, ::step, z_index].flatten()
    z_vec = Z[::step, ::step, z_index].flatten()
    ex_vec = Ex[::step, ::step, z_index].flatten()
    ey_vec = Ey[::step, ::step, z_index].flatten()
    ez_vec = Ez[::step, ::step, z_index].flatten()
    
    # 归一化电场向量
    e_mag = np.sqrt(ex_vec**2 + ey_vec**2 + ez_vec**2)
    scale = 0.3  # 箭头缩放因子
    ex_norm = ex_vec / (e_mag + 1e-10) * scale
    ey_norm = ey_vec / (e_mag + 1e-10) * scale
    ez_norm = ez_vec / (e_mag + 1e-10) * scale
    
    fig.add_trace(
        go.Scatter3d(x=x_vec, y=y_vec, z=z_vec,
                    mode='markers',
                    marker=dict(color=e_mag, colorscale='Plasma', size=3),
                    name='电场起点'),
        row=2, col=2
    )
    
    # 添加电场向量线
    for i in range(0, len(x_vec), 5):  # 进一步减少密度
        fig.add_trace(
            go.Scatter3d(x=[x_vec[i], x_vec[i] + ex_norm[i]],
                        y=[y_vec[i], y_vec[i] + ey_norm[i]],
                        z=[z_vec[i], z_vec[i] + ez_norm[i]],
                        mode='lines',
                        line=dict(color='black', width=2),
                        showlegend=False),
            row=2, col=2
        )
    
    fig.update_layout(
        title=f"三维静电场模拟 (Z切片位置: {slice_z:.1f}m)",
        height=800,
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)"),
        scene2=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)"),
        scene3=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)")
    )
    
    # 分析结果
    analysis = generate_3d_electrostatic_analysis()
    
    return fig, analysis

def plot_3d_magnetic_field(x_range=5, y_range=5, z_range=5, slice_z=0):
    """绘制三维磁场"""
    X, Y, Z, Bx, By, Bz = solver_3d.solve_3d_magnetic_field(
        x_range=(-x_range, x_range),
        y_range=(-y_range, y_range),
        z_range=(-z_range, z_range)
    )
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['3D磁场线', '磁场强度分布'],
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]]
    )
    
    # 磁场强度
    B_magnitude = np.sqrt(Bx**2 + By**2 + Bz**2)
    
    # 找到最接近slice_z的索引
    z_index = np.argmin(np.abs(Z[0, 0, :] - slice_z))
    
    # 1. 电流环显示
    for loop in solver_3d.current_loops:
        theta = np.linspace(0, 2*np.pi, 100)
        if loop['axis'] == 'z':
            x_loop = loop['x'] + loop['radius'] * np.cos(theta)
            y_loop = loop['y'] + loop['radius'] * np.sin(theta)
            z_loop = np.full_like(x_loop, loop['z'])
        elif loop['axis'] == 'x':
            y_loop = loop['y'] + loop['radius'] * np.cos(theta)
            z_loop = loop['z'] + loop['radius'] * np.sin(theta)
            x_loop = np.full_like(y_loop, loop['x'])
        else:  # y轴
            x_loop = loop['x'] + loop['radius'] * np.cos(theta)
            z_loop = loop['z'] + loop['radius'] * np.sin(theta)
            y_loop = np.full_like(x_loop, loop['y'])
        
        color = 'red' if loop['current'] > 0 else 'blue'
        
        fig.add_trace(
            go.Scatter3d(x=x_loop, y=y_loop, z=z_loop,
                        mode='lines',
                        line=dict(color=color, width=8),
                        name=f"电流环 I={loop['current']:.1f}A"),
            row=1, col=1
        )
    
    # 2. 磁场向量
    step = max(1, solver_3d.grid_size // 8)
    x_vec = X[::step, ::step, ::step].flatten()
    y_vec = Y[::step, ::step, ::step].flatten()
    z_vec = Z[::step, ::step, ::step].flatten()
    bx_vec = Bx[::step, ::step, ::step].flatten()
    by_vec = By[::step, ::step, ::step].flatten()
    bz_vec = Bz[::step, ::step, ::step].flatten()
    
    b_mag = np.sqrt(bx_vec**2 + by_vec**2 + bz_vec**2)
    
    # 只显示有显著磁场的点
    threshold = np.max(b_mag) * 0.1
    mask = b_mag > threshold
    
    fig.add_trace(
        go.Scatter3d(x=x_vec[mask], y=y_vec[mask], z=z_vec[mask],
                    mode='markers',
                    marker=dict(color=b_mag[mask], colorscale='Plasma',
                              size=5, colorbar=dict(title="B (T)")),
                    name='磁场强度'),
        row=1, col=2
    )
    
    fig.update_layout(
        title="三维磁场模拟 (基于毕奥-萨伐尔定律)",
        height=600,
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)"),
        scene2=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)")
    )
    
    # 分析结果
    analysis = generate_3d_magnetic_analysis()
    
    return fig, analysis

def plot_3d_wave_field(frequency, x_range=5, y_range=5, z_range=5, slice_z=0):
    """绘制三维电磁波场"""
    X, Y, Z, Ex, Ey, Ez = solver_3d.solve_3d_wave_field(
        frequency=frequency * 1e9,
        x_range=(-x_range, x_range),
        y_range=(-y_range, y_range),
        z_range=(-z_range, z_range)
    )
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['3D波源分布', '电场幅度分布'],
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]]
    )
    
    # 1. 波源显示
    for source in solver_3d.wave_sources:
        fig.add_trace(
            go.Scatter3d(x=[source['x']], y=[source['y']], z=[source['z']],
                        mode='markers',
                        marker=dict(color='red', size=15, symbol='diamond'),
                        name=f"波源 {source['frequency']/1e9:.1f}GHz"),
            row=1, col=1
        )
    
    # 2. 电场幅度分布
    E_magnitude = np.sqrt(np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2)
    
    # 使用体积渲染显示波场
    step = max(1, solver_3d.grid_size // 15)
    x_vol = X[::step, ::step, ::step].flatten()
    y_vol = Y[::step, ::step, ::step].flatten()
    z_vol = Z[::step, ::step, ::step].flatten()
    e_vol = E_magnitude[::step, ::step, ::step].flatten()
    
    # 只显示有显著场的点
    threshold = np.max(e_vol) * 0.2
    mask = e_vol > threshold
    
    fig.add_trace(
        go.Scatter3d(x=x_vol[mask], y=y_vol[mask], z=z_vol[mask],
                    mode='markers',
                    marker=dict(color=e_vol[mask], colorscale='Viridis',
                              size=4, opacity=0.6,
                              colorbar=dict(title="E (V/m)")),
                    name='电场幅度'),
        row=1, col=2
    )
    
    fig.update_layout(
        title=f"三维电磁波模拟 (频率: {frequency:.1f} GHz)",
        height=600,
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)"),
        scene2=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)")
    )
    
    # 分析结果
    analysis = generate_3d_wave_analysis(frequency)
    
    return fig, analysis

def plot_3d_antenna_pattern():
    """绘制三维天线方向图"""
    # 创建球坐标网格
    theta = np.linspace(0, np.pi, 30)
    phi = np.linspace(0, 2*np.pi, 60)
    THETA, PHI = np.meshgrid(theta, phi)
    
    # 计算偶极天线的3D方向图
    pattern_3d = np.abs(np.sin(THETA))**2
    
    # 转换为直角坐标
    r = pattern_3d
    x = r * np.sin(THETA) * np.cos(PHI)
    y = r * np.sin(THETA) * np.sin(PHI)
    z = r * np.cos(THETA)
    
    fig = go.Figure()
    
    # 3D方向图表面
    fig.add_trace(go.Surface(
        x=x, y=y, z=z,
        surfacecolor=pattern_3d,
        colorscale='Plasma',
        opacity=0.8,
        name='3D方向图'
    ))
    
    # 添加坐标轴
    fig.add_trace(go.Scatter3d(
        x=[0, 1.5], y=[0, 0], z=[0, 0],
        mode='lines',
        line=dict(color='red', width=5),
        name='X轴'
    ))
    fig.add_trace(go.Scatter3d(
        x=[0, 0], y=[0, 1.5], z=[0, 0],
        mode='lines',
        line=dict(color='green', width=5),
        name='Y轴'
    ))
    fig.add_trace(go.Scatter3d(
        x=[0, 0], y=[0, 0], z=[0, 1.5],
        mode='lines',
        line=dict(color='blue', width=5),
        name='Z轴'
    ))
    
    fig.update_layout(
        title="三维天线方向图 (偶极天线)",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y", 
            zaxis_title="Z",
            aspectmode='cube'
        ),
        height=600
    )
    
    # 分析结果
    analysis = generate_3d_antenna_analysis()
    
    return fig, analysis

def generate_3d_electrostatic_analysis():
    """生成3D静电场分析结果"""
    analysis = []
    
    analysis.append(html.H5("三维静电场分析结果"))
    analysis.append(html.P(f"3D点电荷数量: {len(solver_3d.charges)}"))
    analysis.append(html.P(f"3D导体数量: {len(solver_3d.conductors)}"))
    
    if solver_3d.charges:
        total_charge = sum(charge['q'] for charge in solver_3d.charges)
        analysis.append(html.P(f"总电荷量: {total_charge:.2f} μC"))
    
    analysis.append(html.Hr())
    analysis.append(html.H6("三维特殊函数应用:"))
    analysis.append(html.Ul([
        html.Li("三维拉普拉斯方程: ∇²V = 0"),
        html.Li("球坐标系勒让德多项式"),
        html.Li("球谐函数展开: Ylm(θ,φ)"),
        html.Li("多极矩分析: 1/r^(l+1)"),
        html.Li("三维梯度: E = -∇V")
    ]))
    
    return analysis

def generate_3d_magnetic_analysis():
    """生成3D磁场分析结果"""
    analysis = []
    
    analysis.append(html.H5("三维磁场分析结果"))
    analysis.append(html.P(f"电流环数量: {len(solver_3d.current_loops)}"))
    
    if solver_3d.current_loops:
        total_current = sum(abs(loop['current']) for loop in solver_3d.current_loops)
        analysis.append(html.P(f"总电流: {total_current:.2f} A"))
    
    analysis.append(html.Hr())
    analysis.append(html.H6("三维磁学特殊函数应用:"))
    analysis.append(html.Ul([
        html.Li("毕奥-萨伐尔定律: dB = (μ₀/4π) I dl×r/r³"),
        html.Li("椭圆积分: 轴向磁场计算"),
        html.Li("贝塞尔函数: 圆柱坐标磁场"),
        html.Li("勒让德函数: 磁偶极展开"),
        html.Li("矢量势: A的旋度得到B")
    ]))
    
    return analysis

def generate_3d_wave_analysis(frequency):
    """生成3D波场分析结果"""
    analysis = []
    
    analysis.append(html.H5("三维电磁波分析结果"))
    analysis.append(html.P(f"波源数量: {len(solver_3d.wave_sources)}"))
    analysis.append(html.P(f"频率: {frequency:.2f} GHz"))
    
    # 计算波长
    c = 3e8
    wavelength = c / (frequency * 1e9)
    analysis.append(html.P(f"真空波长: {wavelength:.3f} m"))
    
    analysis.append(html.Hr())
    analysis.append(html.H6("三维波动特殊函数应用:"))
    analysis.append(html.Ul([
        html.Li("球面波函数: e^(ikr)/r"),
        html.Li("球贝塞尔函数: jₗ(kr), nₗ(kr)"),
        html.Li("球谐函数: Ylm(θ,φ)"),
        html.Li("向量球谐函数: 电磁场模式"),
        html.Li("亥姆霍兹方程: ∇²E + k²E = 0"),
        html.Li("麦克斯韦方程组的球坐标解")
    ]))
    
    return analysis

def generate_3d_antenna_analysis():
    """生成3D天线分析结果"""
    analysis = []
    
    analysis.append(html.H5("三维天线分析结果"))
    analysis.append(html.P("天线类型: 偶极天线"))
    analysis.append(html.P("方向图: 环面形 (toroidal)"))
    
    analysis.append(html.Hr())
    analysis.append(html.H6("三维天线特殊函数应用:"))
    analysis.append(html.Ul([
        html.Li("球坐标辐射积分"),
        html.Li("远场近似: e^(ikr)/r"),
        html.Li("方向性函数: sin²θ"),
        html.Li("辐射阻抗计算"),
        html.Li("极化椭圆分析"),
        html.Li("增益方向图: 4π立体角积分")
    ]))
    
    return analysis

# 运行应用
if __name__ == '__main__':
    print("启动三维电磁场模拟器...")
    print("请在浏览器中访问: http://localhost:8051")
    app.run(debug=True, host='0.0.0.0', port=8051)
