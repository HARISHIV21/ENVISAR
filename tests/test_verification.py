from src.verification.decision import associate_observation, verification_decision

def test_verification_states():
    assert associate_observation((0,0,0),(0.1,0,0))
    assert verification_decision(True,"bin","bin",0.9)=="CONFIRMED"
    assert verification_decision(True,"bin","crate",0.9)=="CONTRADICTED"
    assert verification_decision(False,"bin","bin",0.9)=="UNRESOLVED"
