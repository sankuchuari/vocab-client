mod protocol;
mod test;
mod vocab_pipeline;

use crate::test::{protocol_test,get_json_test, pipeline_async_test};

fn main() -> std::io::Result<()> {
    //protocol_test().expect("protocol test wrong");
    //get_json_test("image0.jpg")?;
    //pipeline_async_test("image0.jpg")?;
    Ok(())
}
