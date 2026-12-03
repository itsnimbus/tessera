use super::{context_bucket, row_bucket};

#[test]
fn bucket_floor_2048() {
    assert_eq!(context_bucket(1, 2048), 2048);
    assert_eq!(context_bucket(256, 2048), 2048);
    assert_eq!(context_bucket(2048, 2048), 2048);
    assert_eq!(context_bucket(1, 1024), 256);
    assert_eq!(context_bucket(300, 1024), 512);
}

#[test]
fn row_bucket_dspark_verify() {
    assert_eq!(row_bucket(1), 1);
    assert_eq!(row_bucket(5), 5);
    assert_eq!(row_bucket(8), 8);
    assert_eq!(row_bucket(9), 9);
    assert_eq!(row_bucket(10), 12);
    assert_eq!(row_bucket(12), 12);
    assert_eq!(row_bucket(13), 16);
}
