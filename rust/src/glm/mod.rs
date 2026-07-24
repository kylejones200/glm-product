//! Native GLM fitting via IRLS (iteratively reweighted least squares).

pub mod design;
pub mod families;
pub mod irls;

pub use design::{build_design_matrix, DesignMatrix};
pub use families::Family;
pub use irls::{fit_glm, FitResult};
