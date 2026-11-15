"""与游戏无关的运行时基础组件。

按需显式导入子模块（例如 ``from .observation import Observation``），
这样 ``--check-config`` 这类轻量入口不会把 numpy 一起拉进来。
"""
