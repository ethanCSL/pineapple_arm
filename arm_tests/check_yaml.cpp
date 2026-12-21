#include "../../pineapple_hardware_interface/src/pineapple_hardware/motor_config.hpp"
#include <cassert>
int main(){
    std::vector<MotorConfig> a,b;
    assert(LoadMotorConfigs("../../pineapple_hardware_interface/config/config_arm.yaml",a));
    assert(LoadMotorConfigs("../../pineapple_hardware_interface/config/config_arm7.yaml.example",b));
    assert(a.size()==1 && b.size()==1 && a[0].dev_sn==b[0].dev_sn && !b[0].set_zero);
    auto& x=a[0]; auto& y=b[0];
    assert(x.can_id_list.size()==6 && y.can_id_list.size()==7);
    for(int i=0;i<6;i++){
        assert(x.can_id_list[i]==y.can_id_list[i] && x.mst_id_list[i]==y.mst_id_list[i]);
        assert(x.motor_type[i]==y.motor_type[i] && x.direction[i]==y.direction[i]);
        assert(x.motor_offset[i]==y.motor_offset[i] && x.pos_limit[i].lower==y.pos_limit[i].lower &&
               x.pos_limit[i].upper==y.pos_limit[i].upper);
    }
    assert(y.can_id_list[6]==7 && y.mst_id_list[6]==23 && y.direction[6]==1 && std::abs(y.motor_offset[6]+2.6898)<1e-9);
    std::cout<<"PASS stock parser, six unchanged, 7/23 appended\n";
}
