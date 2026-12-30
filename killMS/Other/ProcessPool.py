#!/usr/bin/env python
"""
killMS, a package for calibration in radio interferometry.
Copyright (C) 2013-2017  Cyril Tasse, l'Observatoire de Paris,
SKA South Africa, Rhodes University

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
"""

"""
The process pool that all of killMS uses.

DDFacet < 1.0 has a single pool, DDFacet.Other.AsyncProcessPool.APP, that init() configures. From DDFacet 1.0 on there is
no global pool: init() returns a new one, that has to be passed to the DDFacet classes. This module gives killMS one pool
with either version. Job handlers can be registered with APP before init() is called.
"""

from DDFacet.Other import AsyncProcessPool
from DDFacet.Other.AsyncProcessPool import WorkerProcessError

# True if DDFacet classes take the pool as an argument
HAS_POOL_ARGUMENT = not hasattr(AsyncProcessPool, "_init_default")

if HAS_POOL_ARGUMENT:
    APP = AsyncProcessPool.init(Name="killMS", silent_warning=True)
else:
    AsyncProcessPool._init_default()
    APP = AsyncProcessPool.APP


def init(ncpu=None, affinity="disable", verbose=0):
    """Configures APP. Does not start the workers, use APP.startWorkers() for that."""
    if HAS_POOL_ARGUMENT:
        APP.init(ncpu=ncpu or None, requested_worker_cpus=affinity, verbose=verbose)
    else:
        AsyncProcessPool.init(ncpu=ncpu, affinity=affinity, verbose=verbose)
