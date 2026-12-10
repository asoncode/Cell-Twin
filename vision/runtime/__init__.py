"""Python runtime entry points; no native build is required.

Implementation is owned by celltwin.pipeline, avoiding duplicated record types.
"""
from celltwin.pipeline import InspectionPipeline, ReplaySource

__all__ = ['InspectionPipeline', 'ReplaySource']
