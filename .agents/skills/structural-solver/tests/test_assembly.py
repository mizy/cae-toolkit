import numpy as np
import pytest

from assembly import assemble, elasticity_D
from mesh_tet import elevate_tet_mesh


@pytest.mark.parametrize("order", [1, 2])
def test_distinct_element_scales_match_separately_assembled_materials(order):
    nodes = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 1.]])
    elements = np.array([[0, 1, 2, 3], [4, 1, 3, 2]])
    if order == 2:
        mesh = elevate_tet_mesh(nodes, elements, "m", "tetrahedron")
        nodes, elements = mesh.nodes, mesh.elements
    matrix = elasticity_D(1.6e9, .36)
    scales = np.array([.3, .8])
    scaled, volumes = assemble(nodes, elements, matrix, order, element_stiffness_scale=scales)
    expected = sum(assemble(nodes, elements[i:i+1], matrix * scale, order)[0]
                   for i, scale in enumerate(scales))
    _, original_volumes = assemble(nodes, elements, matrix, order)
    np.testing.assert_allclose(scaled.toarray(), expected.toarray(), rtol=1e-13, atol=1e-6)
    np.testing.assert_array_equal(volumes, original_volumes)


@pytest.mark.parametrize("scales", [[1.], [1., 0.], [1., np.nan], [1., -1.]])
def test_element_scale_rejects_invalid_values(scales):
    with pytest.raises(ValueError, match="one finite positive scalar per element"):
        assemble(np.empty((0, 3)), np.empty((2, 4), dtype=int), np.eye(6), 1,
                 element_stiffness_scale=scales)
