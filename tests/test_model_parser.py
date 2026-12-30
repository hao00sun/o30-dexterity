import xml.etree.ElementTree as ET
import pytest
from o30_dexterity.model import joint_configuration


def make_urdf(joint_count=20):
    root=ET.Element("robot",name="linkerhand_O30i_right.urdf")
    for i in range(joint_count+1):
        ET.SubElement(root,"link",name=f"link_{i}")
    for i in range(joint_count):
        j=ET.SubElement(root,"joint",name=f"joint_{i}",type="revolute")
        ET.SubElement(j,"parent",link=f"link_{i}")
        ET.SubElement(j,"child",link=f"link_{i+1}")
        ET.SubElement(j,"limit",lower="-0.5",upper="0.5",effort="1",velocity="1")
    return root


def test_requires_twenty_independent_revolute_joints():
    cfg=joint_configuration(make_urdf())
    assert len(cfg["joints"])==20


def test_rejects_wrong_joint_count():
    with pytest.raises(ValueError,match="requires 20"):
        joint_configuration(make_urdf(19))
